"""
The training loop proper: cross-entropy next-token loss, AdamW, linear
warmup into cosine decay, gradient clipping, periodic checkpointing, and a
JSONL training log so growth over time is inspectable (loss should trend
down as more documents get ingested and more passes run).

Checkpoints save model + optimizer + step count, so a "continual learning"
run picks up exactly where the last one left off rather than restarting
from scratch every time the folder gets a new document.

What makes a step fast here
---------------------------
  * **Batches are gathered straight from the flat token tensor**
    (`CorpusDataset.sample_batch`) instead of going through a DataLoader.
    DataLoader's value is prefetching and worker processes; with an
    already-in-memory tensor there is nothing to prefetch, so all it added
    was per-item Python and a collate copy on every step.
  * **The optimizer state is actually restored.** It was being written into
    every checkpoint and then silently thrown away on load, so each
    continual-learning pass restarted AdamW's moment estimates from zero and
    spent its first steps re-estimating gradient statistics it already knew.
  * **Loss is accumulated on-device** and only pulled to Python every
    `log_every` steps. `loss.item()` forces a synchronisation; doing that
    every step serialises the pipeline on MPS/CUDA for no reason.
  * **Thread count and matmul precision are set explicitly** rather than
    left to whatever the process inherited.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import time
from collections import deque
from pathlib import Path

import torch

import pattern_learner.config as config
from pattern_learner.model.transformer import PatternLearnerTransformer
from pattern_learner.training.dataset import CorpusDataset
from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer


def _lr_at_step(step: int, base_lr: float, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))


def _tune_runtime() -> None:
    """Set the process-wide knobs that affect every subsequent op."""
    train_cfg = config.TRAIN
    threads = getattr(train_cfg, "num_threads", 0)
    if threads:
        torch.set_num_threads(threads)
    # TF32 on Ampere+ is a large free speedup for training at this precision;
    # the guard keeps it a no-op on hardware/builds without it.
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def load_or_init_model(tokenizer: PatternTokenizer, checkpoint_path: Path | None = None
                        ) -> tuple[PatternLearnerTransformer, int]:
    model, step, _ = load_checkpoint(tokenizer, checkpoint_path)
    return model, step


def load_checkpoint(tokenizer: PatternTokenizer, checkpoint_path: Path | None = None
                     ) -> tuple[PatternLearnerTransformer, int, dict | None]:
    """Like load_or_init_model, but also hands back the raw checkpoint so the
    trainer can restore optimizer state (which load_or_init_model discarded)."""
    checkpoint_path = checkpoint_path if checkpoint_path is not None else config.MODEL_CHECKPOINT
    # dataclasses.replace() rather than mutating config.MODEL in place: MODEL
    # is a shared module-level singleton, and silently overwriting its
    # vocab_size as a side effect of "just loading a model" would leak
    # across every other call in the process (and across tests) that reads
    # config.MODEL afterward.
    cfg = dataclasses.replace(config.MODEL, vocab_size=tokenizer.vocab_size)
    model = PatternLearnerTransformer(cfg).to(config.DEVICE)
    start_step = 0
    ckpt = None
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=False)
        if ckpt.get("vocab_size") == cfg.vocab_size:
            model.load_state_dict(ckpt["model_state"])
            start_step = ckpt.get("step", 0)
        else:
            # Tokenizer was retrained with a different vocab size since the
            # last checkpoint -- the embedding table shape no longer
            # matches, so we can't warm-start; log it and start fresh.
            print(
                f"[trainer] checkpoint vocab_size={ckpt.get('vocab_size')} != "
                f"current tokenizer vocab_size={cfg.vocab_size}; starting a fresh model"
            )
            ckpt = None
    return model, start_step, ckpt


def save_checkpoint(model: PatternLearnerTransformer, optimizer: torch.optim.Optimizer,
                     step: int, checkpoint_path: Path | None = None) -> None:
    checkpoint_path = checkpoint_path if checkpoint_path is not None else config.MODEL_CHECKPOINT
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a sibling temp file and rename: os.replace is atomic, so a
    # crash (or Ctrl+C on a watch loop) mid-save can't leave a truncated
    # checkpoint that fails to load on the next run.
    tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "step": step,
            "vocab_size": model.cfg.vocab_size,
            "config": model.cfg.__dict__,
        },
        tmp_path,
    )
    tmp_path.replace(checkpoint_path)


def _log(record: dict) -> None:
    config.TRAINING_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(config.TRAINING_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def train(max_steps: int | None = None) -> dict:
    """Runs one continual-learning pass over the corpus and returns summary
    stats. Safe to call repeatedly as the corpus grows -- it always resumes
    from the last checkpoint."""
    _tune_runtime()
    train_cfg = config.TRAIN
    device = config.DEVICE

    tokenizer = PatternTokenizer()
    dataset = CorpusDataset(tokenizer)

    # On a small/early corpus the number of available windows can be smaller
    # than the configured batch size; clamp so we never ask for more distinct
    # windows than exist. (The original bug this guards against was subtler:
    # a DataLoader with drop_last=True and batch_size > len(dataset) yields
    # zero batches per epoch, which made the training loop spin forever.)
    effective_batch_size = max(1, min(train_cfg.batch_size, len(dataset)))
    random_offsets = getattr(train_cfg, "random_offsets", True)

    model, start_step, ckpt = load_checkpoint(tokenizer)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
        fused=(device == "cuda"),
    )
    if ckpt is not None and "optimizer_state" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        except (ValueError, KeyError) as exc:
            print(f"[trainer] could not restore optimizer state ({exc}); starting fresh")

    generator = torch.Generator().manual_seed(train_cfg.seed + start_step)

    max_steps = max_steps or train_cfg.max_steps_per_run
    log_every = max(1, getattr(train_cfg, "log_every", 50))
    use_amp = bool(getattr(train_cfg, "amp", False)) and device in ("cpu", "cuda")
    amp_dtype = torch.bfloat16

    model.train()
    step = start_step
    recent_losses: deque[float] = deque(maxlen=50)
    loss_sum = torch.zeros((), device=device)
    loss_n = 0
    all_losses_seen = 0
    t0 = time.time()

    for steps_this_run in range(max_steps):
        x, y = dataset.sample_batch(effective_batch_size, device=device,
                                     generator=generator, random_offsets=random_offsets)

        lr = _lr_at_step(step, train_cfg.learning_rate, train_cfg.warmup_steps,
                          start_step + max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # nullcontext rather than autocast(enabled=False): not every backend
        # (MPS in particular) accepts being handed a disabled autocast.
        ctx = (torch.autocast(device_type=device, dtype=amp_dtype)
               if use_amp else contextlib.nullcontext())
        with ctx:
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), y.reshape(-1)
            )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

        # Kept on-device; only synchronised when we actually log.
        loss_sum += loss.detach()
        loss_n += 1
        all_losses_seen += 1
        step += 1

        if step % log_every == 0 or steps_this_run == max_steps - 1:
            recent_losses.append((loss_sum / loss_n).item())
            loss_sum = torch.zeros((), device=device)
            loss_n = 0

        if step % train_cfg.checkpoint_every == 0:
            save_checkpoint(model, optimizer, step)
            if recent_losses:
                _log({"step": step, "loss": recent_losses[-1], "lr": lr,
                      "elapsed_s": time.time() - t0})

    save_checkpoint(model, optimizer, step)

    mean_loss = sum(recent_losses) / len(recent_losses) if recent_losses else None
    summary = {
        "start_step": start_step,
        "end_step": step,
        "steps_run": step - start_step,
        "final_loss": mean_loss,
        "perplexity": math.exp(mean_loss) if mean_loss is not None else None,
        "elapsed_s": time.time() - t0,
        "steps_per_second": all_losses_seen / max(1e-9, time.time() - t0),
        "corpus_chunks": len(dataset),
        "corpus_tokens": int(dataset.ids.numel()),
        "device": device,
    }
    _log({"event": "run_complete", **summary})
    return summary
