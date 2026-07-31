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
import logging
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

import pattern_learner.config as config
from pattern_learner.model.transformer import PatternLearnerTransformer
from pattern_learner.training.dataset import CorpusDataset
from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer

logger = logging.getLogger("pattern_learner.trainer")


def _lr_at_step(step: int, base_lr: float, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))


def _compatible_model_config(model_cfg: config.ModelConfig, ckpt_config: dict) -> bool:
    if not ckpt_config:
        return False
    return (
        model_cfg.context_length == ckpt_config.get("context_length")
        and model_cfg.d_model == ckpt_config.get("d_model")
        and model_cfg.n_layers == ckpt_config.get("n_layers")
        and model_cfg.n_heads == ckpt_config.get("n_heads")
        and model_cfg.d_ff == ckpt_config.get("d_ff")
        and model_cfg.tie_weights == ckpt_config.get("tie_weights")
    )


def _load_state_dict_with_vocab_adaptation(model: PatternLearnerTransformer,
                                           ckpt_state: dict[str, torch.Tensor]) -> None:
    model_state = model.state_dict()
    adapted_state = {}
    for name, param in model_state.items():
        ckpt_param = ckpt_state.get(name)
        if ckpt_param is None:
            continue
        if ckpt_param.shape == param.shape:
            adapted_state[name] = ckpt_param
            continue
        if ckpt_param.ndim == param.ndim and param.shape[1:] == ckpt_param.shape[1:]:
            min_first = min(param.shape[0], ckpt_param.shape[0])
            adapted_param = param.clone()
            adapted_param[:min_first].copy_(ckpt_param[:min_first])
            adapted_state[name] = adapted_param
            logger.info(
                "adapted checkpoint param %s from %s to %s",
                name, tuple(ckpt_param.shape), tuple(param.shape),
            )
    model.load_state_dict(adapted_state, strict=False)


def _param_groups(model: PatternLearnerTransformer, weight_decay: float) -> list[dict]:
    """Split parameters into decayed and non-decayed groups.

    Applying weight decay to every parameter (the previous behaviour) is a
    real error, not a stylistic one. LayerNorm gains and biases are not
    weights in a linear map -- decaying a LayerNorm gain toward zero shrinks
    the normalized activations it is supposed to rescale, fighting the very
    normalization that keeps the residual stream stable. Every reference
    implementation (GPT-2, GPT-3, LLaMA, Mistral, Qwen, Gemma) excludes
    them, along with embeddings in most cases.

    Decay applies to matrices that participate in matrix multiplications
    (>= 2 dimensions); gains, biases and other 1-D tensors are exempt.
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def load_or_init_model(tokenizer: PatternTokenizer, checkpoint_path: Path | None = None
                        ) -> tuple[PatternLearnerTransformer, int]:
    checkpoint_path = checkpoint_path if checkpoint_path is not None else config.MODEL_CHECKPOINT
    # dataclasses.replace() rather than mutating config.MODEL in place: MODEL
    # is a shared module-level singleton, and silently overwriting its
    # vocab_size as a side effect of "just loading a model" would leak
    # across every other call in the process (and across tests) that reads
    # config.MODEL afterward.
    cfg = dataclasses.replace(config.MODEL, vocab_size=tokenizer.vocab_size)
    # Check the config that will actually be built -- with the tokenizer's
    # real vocabulary, not the configured guess -- so an unusable model is
    # rejected before training rather than after hours of flat loss.
    cfg.validate()
    model = PatternLearnerTransformer(cfg).to(config.DEVICE)
    start_step = 0
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=config.DEVICE)
        ckpt_config = ckpt.get("config", {})
        checkpoint_vocab = ckpt.get("vocab_size") or ckpt_config.get("vocab_size")
        try:
            if checkpoint_vocab is not None and checkpoint_vocab != cfg.vocab_size:
                if _compatible_model_config(cfg, ckpt_config):
                    _load_state_dict_with_vocab_adaptation(model, ckpt["model_state"])
                    start_step = ckpt.get("step", 0)
                    logger.info(
                        "warm-started model from checkpoint %s with vocab-size adaptation (%s -> %s)",
                        checkpoint_path, checkpoint_vocab, cfg.vocab_size,
                    )
                else:
                    raise RuntimeError("checkpoint architecture incompatible")
            else:
                model.load_state_dict(ckpt["model_state"])
                start_step = ckpt.get("step", 0)
        except RuntimeError:
            # The checkpoint was produced by an older or different model
            # configuration (for example, a smaller/faster CPU config after
            # a larger GPU-oriented run), so we can't warm-start it.
            logger.warning(
                "[trainer] incompatible checkpoint at %s; starting a fresh model",
                checkpoint_path,
            )
    return model, start_step


def save_checkpoint(model: PatternLearnerTransformer, optimizer: torch.optim.Optimizer,
                     step: int, checkpoint_path: Path | None = None) -> None:
    checkpoint_path = checkpoint_path if checkpoint_path is not None else config.MODEL_CHECKPOINT
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    # A directly-written checkpoint can be truncated if the process is
    # interrupted or the machine loses power.  A corrupt latest checkpoint
    # previously looked like a fresh run, which is indistinguishable from
    # the learner forgetting everything.  Write beside it and atomically
    # replace only after torch has finished serializing.
    temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    try:
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "step": step,
                "vocab_size": model.cfg.vocab_size,
                "config": model.cfg.__dict__,
            },
            temporary_path,
        )
        os.replace(temporary_path, checkpoint_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def _restore_optimizer_state(optimizer: torch.optim.Optimizer, checkpoint_path: Path,
                             expected_step: int) -> bool:
    """Restore Adam moments when the model checkpoint is compatible.

    Loading weights without Adam's moving averages is only a warm start, not
    a genuine resumed training run.  This helper intentionally fails closed:
    a tokenizer vocabulary change can adapt model weights, but its optimizer
    tensors no longer have the right shapes and must be reinitialized.
    """
    if expected_step <= 0 or not checkpoint_path.exists():
        return False
    try:
        checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
        optimizer_state = checkpoint.get("optimizer_state")
        if not optimizer_state:
            return False
        optimizer.load_state_dict(optimizer_state)
        logger.info("resumed optimizer state from %s at step %d", checkpoint_path, expected_step)
        return True
    except (RuntimeError, ValueError, KeyError) as exc:
        logger.warning("could not resume optimizer state from %s (%s); using fresh optimizer", checkpoint_path, exc)
        return False


def _best_checkpoint_path(checkpoint_path: Path | None = None) -> Path:
    checkpoint_path = checkpoint_path if checkpoint_path is not None else config.MODEL_CHECKPOINT
    return checkpoint_path.with_name(checkpoint_path.stem + ".best" + checkpoint_path.suffix)


def _log(record: dict) -> None:
    config.TRAINING_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(config.TRAINING_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@torch.no_grad()
def evaluate(model: PatternLearnerTransformer, dataset: CorpusDataset,
             batch_size: int, max_batches: int = 8) -> float | None:
    """Mean cross-entropy on held-out text.

    This is the number that actually says whether the model is learning
    language rather than memorizing the corpus: training loss falls even
    when the model is only memorizing, but validation loss only falls when
    it has captured something that transfers to text it has not seen.
    """
    if len(dataset) == 0:
        return None
    model.eval()
    loader = DataLoader(dataset, batch_size=max(1, min(batch_size, len(dataset))))
    total, count = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(config.DEVICE), y.to(config.DEVICE)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1)
        )
        total += loss.item()
        count += 1
    model.train()
    return total / count if count else None


def _sample_copy_rate(model: PatternLearnerTransformer, tokenizer: PatternTokenizer,
                       corpus_index, prompt: str, seed: int) -> tuple[str, float]:
    """Generate a short completion and measure how much of it is copied
    verbatim from the training corpus.

    Validation loss only tells you the model still predicts held-out text
    well; it says nothing about whether generation itself has degenerated
    into reciting the corpus, which is the failure mode this project's own
    novelty tooling (novelty.py) exists to catch. Sampling it here, at
    checkpoint time, turns memorization from something checked after the
    fact with a separate `cli novelty` run into a signal visible during
    training itself.
    """
    from pattern_learner.inference.generate import generate
    from pattern_learner.novelty import measure_novelty

    completion = generate(model, tokenizer, prompt, max_new_tokens=60,
                           temperature=0.8, seed=seed)
    report = measure_novelty(completion, corpus_index)
    return completion, report.copy_rate


def _checkpoint_and_eval(
    *, model, optimizer, step, losses, val_dataset, effective_batch_size,
    lr, t0, train_cfg, tokenizer, corpus_index, sample_prompt,
    best_val, evals_without_improvement, stopped_early,
) -> tuple[float, int, bool]:
    """Save a checkpoint, run validation + a memorization/quality sample,
    log it, and update early-stopping state. Called from both the
    in-loop and end-of-loop optimizer-step sites so the two never drift
    out of sync with each other.
    """
    save_checkpoint(model, optimizer, step)
    recent = sum(losses[-50:]) / len(losses[-50:])
    val_loss = evaluate(model, val_dataset, effective_batch_size) if val_dataset else None

    record = {"step": step, "loss": recent, "val_loss": val_loss,
              "lr": lr, "elapsed_s": time.time() - t0}
    msg = f"step {step}: train loss {recent:.4f}"
    if val_loss is not None:
        msg += f", val loss {val_loss:.4f} (val ppl {math.exp(val_loss):.1f})"

    if corpus_index is not None and train_cfg.quality_sample_every:
        sample, copy_rate = _sample_copy_rate(model, tokenizer, corpus_index,
                                               sample_prompt, seed=step)
        record["sample"] = sample
        record["sample_copy_rate"] = copy_rate
        msg += f", copy_rate {copy_rate:.0%}"

    _log(record)
    logger.info(msg)

    # Track the best checkpoint separately from the most recent one. Loss
    # only improves monotonically in expectation, not in practice on a
    # noisy small-batch CPU run, and once the corpus is under-fed relative
    # to the model (see config.describe_data_budget), late steps trade
    # generalization for memorization even while some loss metric still
    # inches down. "Most recently saved" and "best so far" are not
    # guaranteed to be the same checkpoint, so keep both.
    score = val_loss if val_loss is not None else recent
    if score < best_val - 1e-4:
        best_val = score
        evals_without_improvement = 0
        save_checkpoint(model, optimizer, step, checkpoint_path=_best_checkpoint_path())
    elif val_loss is not None and train_cfg.early_stopping:
        evals_without_improvement += 1
        if evals_without_improvement >= train_cfg.early_stopping_patience:
            logger.info(
                "early stop at step %d: validation loss has not improved "
                "in %d evaluations (best %.4f). Continuing would trade "
                "generalization for memorization.",
                step, evals_without_improvement, best_val,
            )
            stopped_early = True

    return best_val, evals_without_improvement, stopped_early


def train(max_steps: int | None = None, val_fraction: float = 0.1) -> dict:
    """Run one continual-learning pass over the corpus and return summary
    stats. Safe to call repeatedly as the corpus grows -- it always resumes
    from the last checkpoint."""
    tokenizer = PatternTokenizer()
    train_cfg = config.TRAIN
    device = config.DEVICE
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    use_amp = bool(train_cfg.use_mixed_precision) and device_type == "cuda" and torch.cuda.is_available()

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    elif device_type == "cpu":
        # PyTorch defaults to a single thread in some container environments,
        # which halves throughput on a 2-core box for no reason. Use every
        # core unless the caller has already chosen a thread count.
        cores = os.cpu_count() or 1
        if torch.get_num_threads() < cores and "OMP_NUM_THREADS" not in os.environ:
            torch.set_num_threads(cores)
            logger.info("using %d CPU threads for training", cores)
    else:
        try:
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            torch.set_num_interop_threads(1)
            torch.backends.mkldnn.enabled = True
        except RuntimeError:
            pass

    # Hold out a validation split when the corpus is big enough to spare
    # one; otherwise train on everything and report no validation number
    # rather than a meaningless one. For lightweight CPU runs we skip the
    # validation split entirely unless a caller explicitly requests it.
    try:
        dataset = CorpusDataset(tokenizer, split="train", val_fraction=val_fraction)
        val_dataset = CorpusDataset(tokenizer, split="val", val_fraction=val_fraction)
    except ValueError:
        dataset = CorpusDataset(tokenizer, split="all")
        val_dataset = None
    # On a small/early corpus, len(dataset) can be smaller than the
    # configured batch size. drop_last=True combined with batch_size >
    # len(dataset) would silently yield zero batches per epoch and spin the
    # `while steps_this_run < max_steps` loop below forever, so clamp the
    # effective batch size and only drop a trailing partial batch when
    # there's more than one full batch available.
    effective_batch_size = max(1, min(train_cfg.batch_size, len(dataset)))
    drop_last = len(dataset) > effective_batch_size
    loader = DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=not str(device).startswith("cpu"),
        drop_last=drop_last,
    )

    model, start_step = load_or_init_model(tokenizer)
    optimizer = torch.optim.AdamW(
        _param_groups(model, train_cfg.weight_decay),
        lr=train_cfg.learning_rate,
        betas=(0.9, 0.95),   # GPT-3/LLaMA/Mistral value; PyTorch defaults to 0.999
        eps=1e-8,
    )
    _restore_optimizer_state(optimizer, config.MODEL_CHECKPOINT, start_step)

    max_steps = max_steps or train_cfg.max_steps_per_run
    accum_steps = max(1, int(train_cfg.gradient_accumulation_steps))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
    autocast_dtype = torch.float16 if device_type == "cuda" else torch.bfloat16
    autocast_context = torch.autocast(device_type=device_type, enabled=use_amp, dtype=autocast_dtype)
    model.train()
    step = start_step
    losses = []
    t0 = time.time()

    # A corpus index for the optional copy-rate sample logged at checkpoints.
    # (see _sample_copy_rate). Built once, reused every checkpoint --
    # rebuilding it per-checkpoint would mean re-indexing the whole corpus
    # every `checkpoint_every` steps. Skipped when the corpus is too small
    # for CorpusIndex to be meaningful (mirrors the val_dataset fallback
    # above) or if novelty measurement fails for any reason -- a broken
    # quality sample must never take down the training run itself.
    corpus_index = None
    sample_prompt = "The"
    if train_cfg.quality_sample_every:
        try:
            from pattern_learner.novelty import CorpusIndex
            corpus_index = CorpusIndex(config.CORPUS_FILE.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            logger.warning("could not build corpus index for copy-rate sampling; skipping", exc_info=True)

    optimizer_updates = 0
    batches_processed = 0
    micro_batches = 0
    best_val = float("inf")
    evals_without_improvement = 0
    stopped_early = False

    def optimizer_step() -> None:
        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    def maybe_checkpoint(lr: float) -> None:
        nonlocal best_val, evals_without_improvement, stopped_early
        if step % train_cfg.checkpoint_every == 0 and losses:
            best_val, evals_without_improvement, stopped_early = _checkpoint_and_eval(
                model=model, optimizer=optimizer, step=step, losses=losses,
                val_dataset=val_dataset, effective_batch_size=effective_batch_size,
                lr=lr, t0=t0, train_cfg=train_cfg, tokenizer=tokenizer,
                corpus_index=(
                    corpus_index if train_cfg.quality_sample_every
                    and step % train_cfg.quality_sample_every == 0 else None
                ),
                sample_prompt=sample_prompt,
                best_val=best_val, evals_without_improvement=evals_without_improvement,
                stopped_early=stopped_early,
            )
        elif step % train_cfg.save_every == 0:
            save_checkpoint(model, optimizer, step)
            logger.info("saved resumable checkpoint at step %d", step)

    # A lightweight heartbeat, separate from maybe_checkpoint above. Full
    # checkpointing runs validation and a copy-rate sample, which is too
    # expensive to do often; but with no output at all between checkpoints, a
    # slow CPU run (a few seconds per optimizer step is normal for this
    # project's model sizes) looks identical to a hang. This logs just the
    # loss and rate, cheaply, every `heartbeat_every` steps.
    heartbeat_every = max(1, min(train_cfg.checkpoint_every, 20))
    last_heartbeat_t = t0
    last_heartbeat_step = start_step

    def maybe_heartbeat() -> None:
        nonlocal last_heartbeat_t, last_heartbeat_step
        if step % heartbeat_every != 0 or step == last_heartbeat_step:
            return
        now = time.time()
        recent = sum(losses[-heartbeat_every:]) / len(losses[-heartbeat_every:])
        steps_done = step - last_heartbeat_step
        rate = steps_done / (now - last_heartbeat_t) if now > last_heartbeat_t else 0.0
        remaining = max_steps - optimizer_updates
        eta_min = remaining / rate / 60 if rate > 0 else float("inf")
        eta_str = f"{eta_min:.1f} min" if eta_min != float("inf") else "?"
        logger.info(
            "step %d/%d: loss %.4f  (%.2f steps/s, ~%s remaining)",
            step, start_step + max_steps, recent, rate, eta_str,
        )
        last_heartbeat_t = now
        last_heartbeat_step = step

    while optimizer_updates < max_steps and not stopped_early:
        for x, y in loader:
            if optimizer_updates >= max_steps or stopped_early:
                break
            x, y = x.to(device), y.to(device)

            # Schedule over progress within THIS run, not the cumulative
            # step count. Passing the global `step` alongside a
            # `start_step + max_steps` horizon meant progress reset toward
            # zero on every resume, so across 74,000 steps the learning rate
            # never decayed off its peak and the loss sat flat at ~5.5.
            lr = _lr_at_step(optimizer_updates, train_cfg.learning_rate,
                              train_cfg.warmup_steps, max_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            with autocast_context:
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

            scaled_loss = loss / accum_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            micro_batches += 1
            batches_processed += 1
            if micro_batches % accum_steps == 0:
                optimizer_step()
                micro_batches = 0
                losses.append(loss.item())
                optimizer_updates += 1
                step += 1

                # Checkpointing lives inside the optimizer-update branch:
                # `step` only advances here, so testing it once per micro
                # batch would fire repeatedly for the same step whenever
                # gradient accumulation is enabled.
                maybe_checkpoint(lr)
                maybe_heartbeat()

        if micro_batches > 0 and optimizer_updates < max_steps and not stopped_early:
            optimizer_step()
            micro_batches = 0
            losses.append(loss.item())
            optimizer_updates += 1
            step += 1
            maybe_checkpoint(lr)
            maybe_heartbeat()

    save_checkpoint(model, optimizer, step)
    final_loss = sum(losses[-50:]) / len(losses[-50:]) if losses else None
    final_val = evaluate(model, val_dataset, effective_batch_size) if val_dataset else None
    summary = {
        "start_step": start_step,
        "end_step": step,
        "steps_run": optimizer_updates,
        "batches_processed": batches_processed,
        "train_loss": final_loss,
        "train_perplexity": math.exp(final_loss) if final_loss is not None else None,
        "val_loss": final_val,
        "val_perplexity": math.exp(final_val) if final_val is not None else None,
        "best_val_loss": best_val if best_val != float("inf") else None,
        "stopped_early": stopped_early,
        "elapsed_s": time.time() - t0,
        "train_chunks": len(dataset),
        "val_chunks": len(val_dataset) if val_dataset else 0,
    }
    _log({"event": "run_complete", **summary})
    return summary
