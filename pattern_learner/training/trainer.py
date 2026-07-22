"""
The training loop proper: cross-entropy next-token loss, AdamW, linear
warmup into cosine decay, gradient clipping, periodic checkpointing, and a
JSONL training log so growth over time is inspectable (loss should trend
down as more documents get ingested and more passes run).

Checkpoints save model + optimizer + step count, so a "continual learning"
run picks up exactly where the last one left off rather than restarting
from scratch every time the folder gets a new document.
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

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


def load_or_init_model(tokenizer: PatternTokenizer, checkpoint_path: Path | None = None
                        ) -> tuple[PatternLearnerTransformer, int]:
    checkpoint_path = checkpoint_path if checkpoint_path is not None else config.MODEL_CHECKPOINT
    # dataclasses.replace() rather than mutating config.MODEL in place: MODEL
    # is a shared module-level singleton, and silently overwriting its
    # vocab_size as a side effect of "just loading a model" would leak
    # across every other call in the process (and across tests) that reads
    # config.MODEL afterward.
    cfg = dataclasses.replace(config.MODEL, vocab_size=tokenizer.vocab_size)
    model = PatternLearnerTransformer(cfg).to(config.DEVICE)
    start_step = 0
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=config.DEVICE)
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
    return model, start_step


def save_checkpoint(model: PatternLearnerTransformer, optimizer: torch.optim.Optimizer,
                     step: int, checkpoint_path: Path | None = None) -> None:
    checkpoint_path = checkpoint_path if checkpoint_path is not None else config.MODEL_CHECKPOINT
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "step": step,
            "vocab_size": model.cfg.vocab_size,
            "config": model.cfg.__dict__,
        },
        checkpoint_path,
    )


def _log(record: dict) -> None:
    config.TRAINING_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(config.TRAINING_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def train(max_steps: int | None = None) -> dict:
    """Runs one continual-learning pass over the corpus and returns summary
    stats. Safe to call repeatedly as the corpus grows -- it always resumes
    from the last checkpoint."""
    tokenizer = PatternTokenizer()
    dataset = CorpusDataset(tokenizer)
    train_cfg = config.TRAIN
    # On a small/early corpus, len(dataset) can be smaller than the
    # configured batch size. drop_last=True combined with batch_size >
    # len(dataset) would silently yield zero batches per epoch and spin the
    # `while steps_this_run < max_steps` loop below forever, so clamp the
    # effective batch size and only drop a trailing partial batch when
    # there's more than one full batch available.
    effective_batch_size = max(1, min(train_cfg.batch_size, len(dataset)))
    drop_last = len(dataset) > effective_batch_size
    loader = DataLoader(dataset, batch_size=effective_batch_size, shuffle=True, drop_last=drop_last)

    model, start_step = load_or_init_model(tokenizer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.learning_rate,
                                   weight_decay=train_cfg.weight_decay)

    max_steps = max_steps or train_cfg.max_steps_per_run
    model.train()
    step = start_step
    losses = []
    t0 = time.time()

    steps_this_run = 0
    while steps_this_run < max_steps:
        for x, y in loader:
            if steps_this_run >= max_steps:
                break
            x, y = x.to(config.DEVICE), y.to(config.DEVICE)

            lr = _lr_at_step(step, train_cfg.learning_rate, train_cfg.warmup_steps,
                              start_step + max_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1)
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()

            losses.append(loss.item())
            step += 1
            steps_this_run += 1

            if step % train_cfg.checkpoint_every == 0:
                save_checkpoint(model, optimizer, step)
                _log({"step": step, "loss": sum(losses[-50:]) / len(losses[-50:]),
                      "lr": lr, "elapsed_s": time.time() - t0})

    save_checkpoint(model, optimizer, step)
    summary = {
        "start_step": start_step,
        "end_step": step,
        "steps_run": steps_this_run,
        "final_loss": sum(losses[-50:]) / len(losses[-50:]) if losses else None,
        "perplexity": math.exp(sum(losses[-50:]) / len(losses[-50:])) if losses else None,
        "elapsed_s": time.time() - t0,
        "corpus_chunks": len(dataset),
    }
    _log({"event": "run_complete", **summary})
    return summary
