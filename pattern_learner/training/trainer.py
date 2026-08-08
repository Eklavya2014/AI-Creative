"""
The training loop proper: cross-entropy next-token loss, AdamW, linear
warmup into cosine decay, gradient clipping, periodic checkpointing, and a
JSONL training log so growth over time is inspectable (loss should trend
down as more documents get ingested and more passes run).

Checkpoints save model + optimizer + step count, so a "continual learning"
run picks up exactly where the last one left off rather than restarting
from scratch every time the folder gets a new document.

When early stopping fires, the checkpoint written is the best model the run
found, not the last one it computed -- stopping `patience` evaluations after
the best and then saving the current weights would hand back a model the run
had already improved on.

On throughput: the step loop here is close to backend-bound at the default
model size (measured at ~0.030 s/step on Apple-silicon MPS at d_model 256 /
3 layers / batch 8, of which checkpointing is ~1% and host-side bookkeeping
almost nothing). The knobs that matter for wall-clock are the ones in
TrainingConfig -- batch_size, max_steps_per_run, checkpoint_every -- and the
measurements behind their defaults are recorded next to them in config.py.
Look there before optimizing this file.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import time
from collections import deque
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


def load_or_init_model(tokenizer: PatternTokenizer, checkpoint_path: Path | None = None,
                        with_optimizer_state: bool = False):
    """Build the model, warm-starting from a checkpoint when one is usable.

    Returns `(model, start_step)`, or `(model, start_step, optimizer_state)`
    when `with_optimizer_state` is set. The optimizer state is returned only
    when the checkpoint loaded *without* vocabulary adaptation: adaptation
    resizes the embedding table, and AdamW's saved moment tensors are keyed
    positionally to the old shapes, so restoring them onto resized
    parameters would either raise or silently corrupt the moments.
    """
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
    optimizer_state = None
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
                # Only safe in this branch: the architecture matched exactly,
                # so AdamW's saved moments line up with the live parameters.
                optimizer_state = ckpt.get("optimizer_state")
        except RuntimeError:
            # The checkpoint was produced by an older or different model
            # configuration (for example, a smaller/faster CPU config after
            # a larger GPU-oriented run), so we can't warm-start it.
            logger.warning(
                "[trainer] incompatible checkpoint at %s; starting a fresh model",
                checkpoint_path,
            )
    if with_optimizer_state:
        return model, start_step, optimizer_state
    return model, start_step


def save_checkpoint(model: PatternLearnerTransformer, optimizer: torch.optim.Optimizer,
                     step: int, checkpoint_path: Path | None = None) -> None:
    checkpoint_path = checkpoint_path if checkpoint_path is not None else config.MODEL_CHECKPOINT
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a sibling temp file and rename. os.replace is atomic, so
    # interrupting a save -- Ctrl+C on a watch loop, an OOM kill mid-write --
    # can't leave a truncated checkpoint that fails to load on the next run.
    # Without this the failure mode is losing the entire training run.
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


def _configure_threads(train_cfg: config.TrainingConfig, device_type: str) -> None:
    """Give the run every core it is allowed to use.

    `TrainingConfig.num_threads` documented a thread count that nothing read,
    and the MPS path pinned torch to 4 threads regardless of the machine.
    Honouring the knob is mostly a correctness fix rather than a speed one:
    measured at the default model size on a 14-core box, 4 threads and 14
    threads came out the same (0.0308 s/step either way), because the step is
    dominated by the accelerator and not by host-side work. It matters on a
    CPU-only run, and it matters that the setting does what it says.
    """
    requested = int(getattr(train_cfg, "num_threads", 0) or 0)
    if requested <= 0:
        if "OMP_NUM_THREADS" in os.environ:
            return   # the caller has already chosen; don't fight them
        requested = os.cpu_count() or 1
    try:
        torch.set_num_threads(requested)
    except RuntimeError:
        return
    logger.info("using %d torch threads for training", torch.get_num_threads())

    if device_type == "cuda":
        torch.backends.cudnn.benchmark = True
        # TF32 matmuls on Ampere and later, at a precision loss immaterial
        # next to the noise in SGD. Not measured here (no CUDA device on the
        # machine this was written on) -- it is off by default in torch and
        # is the standard setting for training workloads.
        torch.set_float32_matmul_precision("high")


def _configure_precision(train_cfg: config.TrainingConfig, device_type: str):
    """Resolve the autocast settings for this device.

    Returns `(enabled, dtype, grad_scaler)`. Only fp16 needs a gradient
    scaler; bfloat16 carries fp32's exponent range, so gradients neither
    overflow nor flush to zero and scaling would be pure overhead.

    Both `TrainingConfig.amp` and `use_mixed_precision` turn this on --
    `amp` was documented as the CPU/ARM knob but was never read by anything,
    and mixed precision was hard-gated to CUDA, so on this machine there was
    no combination of settings that enabled it.
    """
    requested = bool(getattr(train_cfg, "amp", False)) or bool(train_cfg.use_mixed_precision)
    if not requested:
        return False, torch.float32, None

    if device_type == "cuda" and torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, None
        return True, torch.float16, torch.amp.GradScaler("cuda", enabled=True)
    if device_type in ("mps", "cpu"):
        # bf16 autocast is supported on both, but throughput depends on the
        # chip (AVX-512 / recent ARM win, older hardware does not), which is
        # why this stays opt-in rather than defaulting on.
        return True, torch.bfloat16, None

    logger.warning("mixed precision requested but unavailable on %s; using fp32", device_type)
    return False, torch.float32, None


def train(max_steps: int | None = None, val_fraction: float = 0.1) -> dict:
    """Run one continual-learning pass over the corpus and return summary
    stats. Safe to call repeatedly as the corpus grows -- it always resumes
    from the last checkpoint."""
    tokenizer = PatternTokenizer()
    train_cfg = config.TRAIN
    device = config.DEVICE
    # The real device family, not a cuda/cpu binary. Getting this wrong sent
    # every Apple-silicon run down the "cpu" branch, which capped it at 4
    # threads and made autocast unreachable.
    device_type = str(device).split(":")[0]

    # A run that cannot be reproduced cannot be compared against the run
    # before it, which is the whole point of logging loss over time.
    # TrainingConfig.seed has been in the config since the beginning and was
    # never actually applied to anything.
    torch.manual_seed(train_cfg.seed)

    _configure_threads(train_cfg, device_type)
    use_amp, autocast_dtype, scaler = _configure_precision(train_cfg, device_type)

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
    # Shuffling used to be switched off on CPU, and the validation split
    # discarded there too. Neither was a speed trade: the dataset is an
    # in-memory tensor, so shuffling is an index permutation, and dropping
    # validation also silently disabled early stopping -- leaving CPU runs to
    # train past the point where they were still learning anything, with no
    # number in the log that would have shown it.
    loader = DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=True,
        drop_last=drop_last,
    )

    model, start_step, optimizer_state = load_or_init_model(
        tokenizer, with_optimizer_state=True
    )
    # fused AdamW folds the whole parameter update into one CUDA kernel
    # instead of a per-tensor loop; `foreach` is the same idea for the other
    # backends. Both are strictly faster where supported and numerically
    # equivalent, so the only reason to pass them explicitly is that torch
    # will not always pick them by default.
    adamw_kwargs = {}
    if device_type == "cuda":
        adamw_kwargs["fused"] = True
    elif device_type != "mps":
        adamw_kwargs["foreach"] = True
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.learning_rate,
                                       weight_decay=train_cfg.weight_decay, **adamw_kwargs)
    except (RuntimeError, ValueError):
        optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.learning_rate,
                                       weight_decay=train_cfg.weight_decay)
    # Every checkpoint has always stored optimizer_state, but nothing ever
    # read it back -- so each continual-learning pass silently restarted
    # AdamW's moment estimates from zero and spent its first steps
    # re-deriving gradient statistics it had already computed.
    if optimizer_state is not None:
        try:
            optimizer.load_state_dict(optimizer_state)
            logger.info("restored optimizer state from checkpoint (step %d)", start_step)
        except (ValueError, KeyError) as exc:
            logger.warning("could not restore optimizer state (%s); starting fresh", exc)

    max_steps = max_steps or train_cfg.max_steps_per_run
    accum_steps = max(1, int(train_cfg.gradient_accumulation_steps))
    autocast_context = torch.autocast(device_type=device_type, enabled=use_amp,
                                       dtype=autocast_dtype)
    model.train()
    step = start_step
    # Loss values are kept as detached device tensors and only pulled across
    # to the host when something actually prints them. `loss.item()` on every
    # optimizer step forces a device-to-host sync, which stalls the pipeline:
    # the CPU waits for the accelerator to finish the step it just queued
    # instead of queueing the next one. (Worth keeping in proportion -- at
    # this model size the step is short enough that the measured saving is
    # about 1%. It costs nothing, but it is not where a slow run's time goes.)
    #
    # Bounded, because only the most recent values are ever read and a long
    # run would otherwise accumulate one small device allocation per step.
    window_size = max(50, train_cfg.log_every)
    losses: deque[torch.Tensor] = deque(maxlen=window_size)
    t0 = time.time()

    def _mean_recent(n: int) -> float:
        window = list(losses)[-n:]
        return torch.stack(window).mean().item()


    optimizer_updates = 0
    batches_processed = 0
    micro_batches = 0
    best_val = float("inf")
    evals_without_improvement = 0
    stopped_early = False
    best_step = start_step
    best_state: dict[str, torch.Tensor] | None = None

    # The end-of-epoch flush below used to be a verbatim copy of the whole
    # optimizer-update-and-checkpoint body. Two copies of the early-stopping
    # logic is two places to fix every time it changes, so both now call
    # these.

    def _apply_gradients() -> None:
        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    def _checkpoint_and_evaluate(lr: float) -> None:
        nonlocal best_val, best_step, best_state, evals_without_improvement, stopped_early

        save_checkpoint(model, optimizer, step)
        recent = _mean_recent(50)
        val_loss = evaluate(model, val_dataset, effective_batch_size) if val_dataset else None
        _log({"step": step, "loss": recent, "val_loss": val_loss,
              "lr": lr, "elapsed_s": time.time() - t0})
        msg = f"step {step}: train loss {recent:.4f}"
        if val_loss is not None:
            msg += f", val loss {val_loss:.4f} (val ppl {math.exp(val_loss):.1f})"
        logger.info(msg)

        # Early stopping on held-out loss. Training loss keeps falling long
        # after the model has stopped learning language and started reciting
        # the corpus; validation loss is what actually turns around at that
        # point, so it is the signal worth stopping on.
        if val_loss is None or not train_cfg.early_stopping:
            return
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_step = step
            # Keep the weights that earned this score. Early stopping fires
            # `patience` evaluations *after* the best model, and the run then
            # saved whatever was current -- so the checkpoint left on disk was
            # reliably a worse model than one the run had already produced,
            # which defeats the point of stopping early at all.
            best_state = {k: v.detach().to("cpu", copy=True)
                          for k, v in model.state_dict().items()}
            evals_without_improvement = 0
            return

        evals_without_improvement += 1
        if evals_without_improvement >= train_cfg.early_stopping_patience:
            logger.info(
                "early stop at step %d: validation loss has not improved "
                "in %d evaluations (best %.4f at step %d). Continuing would "
                "trade generalization for memorization.",
                step, evals_without_improvement, best_val, best_step,
            )
            stopped_early = True

    while optimizer_updates < max_steps and not stopped_early:
        for x, y in loader:
            if optimizer_updates >= max_steps or stopped_early:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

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
                _apply_gradients()
                micro_batches = 0
                losses.append(loss.detach().float())
                optimizer_updates += 1
                step += 1

                # Checkpointing lives inside the optimizer-update branch:
                # `step` only advances here, so testing it once per micro
                # batch would fire repeatedly for the same step whenever
                # gradient accumulation is enabled.
                if step % train_cfg.checkpoint_every == 0 and losses:
                    _checkpoint_and_evaluate(lr)
                elif step % train_cfg.log_every == 0 and losses:
                    # A progress line between checkpoints. log_every has been
                    # in the config since the start and was never read, so a
                    # run at the default checkpoint interval showed nothing
                    # at all for its first 250 steps.
                    logger.info(
                        "step %d: train loss %.4f (lr %.2e, %.3fs/step)",
                        step, _mean_recent(train_cfg.log_every), lr,
                        (time.time() - t0) / max(1, optimizer_updates),
                    )

        if micro_batches > 0 and optimizer_updates < max_steps and not stopped_early:
            _apply_gradients()
            micro_batches = 0
            losses.append(loss.detach().float())
            optimizer_updates += 1
            step += 1

            if step % train_cfg.checkpoint_every == 0 and losses:
                _checkpoint_and_evaluate(lr)

    # Restoring the best weights is what makes the saved model the best one
    # the run found, rather than the last one it happened to compute.
    if stopped_early and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        logger.info("restored the best checkpoint (step %d, val loss %.4f)",
                     best_step, best_val)
        step = best_step

    save_checkpoint(model, optimizer, step)
    final_loss = _mean_recent(50) if losses else None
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
        "best_step": best_step if best_state is not None else None,
        "stopped_early": stopped_early,
        "elapsed_s": time.time() - t0,
        "seconds_per_step": (time.time() - t0) / optimizer_updates if optimizer_updates else None,
        "train_chunks": len(dataset),
        "val_chunks": len(val_dataset) if val_dataset else 0,
        "device": str(device),
        "mixed_precision": str(autocast_dtype).replace("torch.", "") if use_amp else None,
        "random_offsets": getattr(dataset, "random_offsets", False),
    }
    _log({"event": "run_complete", **summary})
    return summary
