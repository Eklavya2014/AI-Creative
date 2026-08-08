"""
Central configuration for the Pattern Learner system.

Every tunable knob lives here so the rest of the codebase never hardcodes a
path or hyperparameter. Defaults are deliberately small: this box has 2 CPU
cores and no GPU, so the default model is sized to actually finish a
training pass in minutes, not days. Bump ModelConfig up freely on better
hardware -- nothing else in the code assumes these specific numbers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

INCOMING_DIR = ROOT_DIR / "data" / "incoming"      # drop PDFs / txt here
# Dialogue files (*.dlg) teaching the system how to interact -- see
# pattern_learner/interaction/format.py. Kept in a separate folder from
# incoming/ because they are a different kind of input: incoming/ teaches
# what English looks like, interactions/ teaches what a turn looks like.
INTERACTIONS_DIR = ROOT_DIR / "data" / "interactions"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"     # extracted plain text lives here
CORPUS_FILE = ROOT_DIR / "data" / "corpus.txt"      # flat concatenation used for training
STATE_DB = ROOT_DIR / "data" / "ingestion_state.sqlite3"

CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
TOKENIZER_PATH = CHECKPOINT_DIR / "tokenizer.json"
MODEL_CHECKPOINT = CHECKPOINT_DIR / "model.pt"
TRAINING_LOG = ROOT_DIR / "logs" / "training_log.jsonl"

GRAMMAR_DB = ROOT_DIR / "grammar_db" / "grammar.sqlite3"
INTERACTION_DB = ROOT_DIR / "interaction_db" / "interaction.sqlite3"

for d in (INCOMING_DIR, INTERACTIONS_DIR, PROCESSED_DIR, CHECKPOINT_DIR,
          GRAMMAR_DB.parent, INTERACTION_DB.parent, TRAINING_LOG.parent):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """Model size.

    The critical number is not any single field but the ratio of parameters
    to available training tokens. A model with far more parameters than
    training tokens will memorize its corpus verbatim, because storing the
    text is a cheaper way to reduce loss than learning generalizable
    structure -- and no amount of sampling tuning hides that.

    Roughly 20 training tokens per parameter is a healthy target. Use
    `estimate_parameters()` and `describe_data_budget()` below to check the
    ratio before committing to a long training run.

    These defaults are sized for a corpus of a few million tokens (roughly
    10-30 MB of text). Scale them up as the corpus grows -- and note that at
    small sizes the token embedding table dominates the parameter count, so
    `vocab_size` is as effective a lever as depth or width.

    Reference points at these settings:
        vocab 4000, d_model 128, 3 layers  ->  ~1.1M parameters
        vocab 8000, d_model 256, 6 layers  ->  ~6.8M parameters

    There is also a hard floor below which a transformer cannot represent
    language at all, no matter how long it trains. `d_model` is the number
    of dimensions available to encode the meaning of every token; at 16
    dimensions, 8000 words are crushed into a space too small to separate
    them, and the model emits high-frequency subword fragments that run
    together into non-words. A one-layer, one-head model additionally has
    no capacity to compose: attention needs multiple heads to track
    different relations, and depth to build phrases out of words.

    Empirically, coherent word forms need d_model >= 128 with at least 3
    layers and 4 heads. `validate()` below enforces that floor rather than
    letting a too-small config train for hours and produce noise.
    """
    # Sized against a ~6.5M-token corpus. d_model was doubled from 128 to
    # 256 only once the corpus could support it: at 2.5M tokens the same
    # change would have dropped the ratio to 0.55 tokens/parameter, worse
    # than the 1.50 it replaced. At 6.5M tokens it lands at ~1.45, so the
    # extra width buys representational capacity instead of memorization.
    #
    # Doubling d_model doubles the embedding table and quadruples the
    # attention matrices, so n_heads and d_ff scale with it to keep the
    # head dimension (d_model / n_heads = 32) and the feed-forward ratio
    # (d_ff = 4 * d_model) at their usual proportions.
    vocab_size: int = 8000          # must match the trained BPE tokenizer
    context_length: int = 256       # max tokens of self-attention context
    d_model: int = 256              # embedding / residual stream width
    n_layers: int = 3               # number of transformer blocks
    n_heads: int = 8                # self-attention heads (d_model must divide evenly)
    d_ff: int = 1024                # feed-forward inner dimension
    dropout: float = 0.1            # tie_weights + dropout are the main regularizers
    tie_weights: bool = True        # tie input embedding and output projection

    # Set on configs built deliberately small for unit tests, where the
    # point is to exercise the training loop in seconds rather than to
    # produce language. Never set this on a real run: the capacity floors
    # below are what stop a model from training for hours and emitting
    # merged word fragments.
    allow_undersized: bool = False

    def validate(self) -> None:
        """Fail loudly on a config that cannot produce language.

        These are not style preferences. Each check below corresponds to a
        failure mode that is invisible until hours of training have already
        been spent, and that no amount of further training repairs.
        """
        # Head divisibility is a hard correctness constraint, not a capacity
        # floor, so it is checked even for undersized test configs.
        if self.d_model % self.n_heads:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.allow_undersized:
            return
        if self.d_model < 128:
            raise ValueError(
                f"d_model={self.d_model} is too small to represent language. Every token "
                f"must be encoded in {self.d_model} dimensions, which forces distinct "
                "words to collide; generation degenerates into merged subword fragments. "
                "Use d_model >= 128."
            )
        if self.n_layers < 3:
            raise ValueError(
                f"n_layers={self.n_layers} is too shallow. With fewer than 3 blocks the "
                "model cannot compose words into phrases -- attention moves information "
                "but there is no depth left to combine it. Use n_layers >= 3."
            )
        if self.n_heads < 4:
            raise ValueError(
                f"n_heads={self.n_heads} is too few. Separate heads specialize on "
                "different relations (local n-grams, syntax, longer-range reference); "
                "with one or two, the model tracks only the most frequent. Use n_heads >= 4."
            )
        if self.context_length < 128:
            raise ValueError(
                f"context_length={self.context_length} tokens is too short to learn "
                "sentence structure -- roughly "
                f"{self.context_length * 4} characters of memory, well under one "
                "sentence. Use context_length >= 128."
            )
        # The embedding table should not be the whole model. When it is, the
        # transformer body has almost no capacity and the model can only
        # learn token frequencies.
        embedding = self.vocab_size * self.d_model
        body = self.n_layers * (
            4 * self.d_model * self.d_model + 2 * self.d_model * self.d_ff
        )
        if body < embedding * 0.25:
            raise ValueError(
                f"transformer body ({body:,} params) is tiny next to the embedding table "
                f"({embedding:,} params). Almost all capacity is spent storing tokens "
                "rather than modelling how they combine. Increase n_layers/d_ff, or "
                "reduce vocab_size."
            )


@dataclass
class TrainingConfig:
    # Tokens/second is roughly flat across batch sizes, so a smaller batch
    # buys many more optimizer steps per hour -- which is what drives
    # convergence here. Measured on 2 CPU cores at context 256: bs=8 gives
    # 0.60s/step, bs=32 gives 2.58s/step for the same throughput.
    # Re-measured on Apple-silicon MPS (14 cores, same context, d_model 256,
    # 3 layers), where a GPU backend might have been expected to reward
    # bigger batches -- it barely does, so the conclusion is unchanged:
    #     bs=8   0.030 s/step    68k tok/s   1.00x
    #     bs=32  0.098 s/step    83k tok/s   1.22x
    #     bs=128 0.384 s/step    85k tok/s   1.25x
    # A 4x larger batch costs 3.3x the wall-clock per step to gain 22%
    # throughput, i.e. far fewer optimizer updates for the same hour.
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 200
    max_steps_per_run: int = 6000   # one "continual learning" pass caps out here
    grad_clip: float = 1.0
    # Must stay well below max_steps_per_run. Checkpointing is also when
    # validation and early stopping run, so a checkpoint interval larger
    # than the run length means neither ever fires: the previous settings
    # (200 steps, checkpoint every 2000) logged val_loss=None forever and
    # silently disabled early stopping.
    checkpoint_every: int = 250
    seed: int = 1337
    # Stop when held-out loss stops improving. Without this, extra steps on
    # a small corpus actively make generation worse: training loss keeps
    # falling while the model shifts from learning language to reciting
    # documents.
    early_stopping: bool = True
    early_stopping_patience: int = 2   # evaluations without improvement before stopping
    gradient_accumulation_steps: int = 1
    use_mixed_precision: bool = False

    # --- throughput knobs ---------------------------------------------------
    # Checkpointing is a full serialize-and-fsync of the model + optimizer.
    # At the default checkpoint_every it is a rounding error; if you drop
    # that to every few steps on a big model it stops being one.
    num_threads: int = 0             # 0 = one per core (OMP_NUM_THREADS wins if set)
    # bfloat16 autocast, on whichever backend is in use (CUDA, MPS or CPU).
    # Strongly arch-dependent, which is why it stays opt-in and off by
    # default -- measured here at d_model 256 / 3 layers / batch 8 it is a
    # 7% *regression* on MPS (0.0334 vs 0.0308 s/step): the model is small
    # enough that the per-op cast costs more than the cheaper matmuls save.
    # Expect it to pay off on CUDA and on materially larger models. Measure
    # a short run both ways before leaving it on.
    amp: bool = False
    # Sample training windows at random offsets instead of only at fixed
    # context_length boundaries. Same cost per step, strictly more of the
    # corpus visible to the model (a chunk boundary otherwise permanently
    # hides every window that straddles it -- at context_length 256 that is
    # 255 of every 256 windows in the corpus). Validation ignores this and
    # always uses fixed boundaries, so its loss stays comparable run to run.
    random_offsets: bool = True
    # Steps between progress lines. Checkpoints always log regardless.
    log_every: int = 50


@dataclass
class SamplingConfig:
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    max_new_tokens: int = 200


@dataclass
class IngestionConfig:
    poll_interval_seconds: float = 5.0
    # Prose sources. `.dlg` is deliberately NOT here: dialogue files go
    # through a different parser and a different knowledge base, and are
    # discovered from INTERACTIONS_DIR rather than mixed in with prose.
    supported_extensions: tuple = (".pdf", ".txt", ".md")
    dialogue_extensions: tuple = (".dlg",)
    retrain_tokenizer_every_n_docs: int = 25
    auto_train_every_n_docs: int = 5
    # Processes used for text extraction in a batch ingest. 0 = one per core.
    extract_workers: int = 0
    # Don't touch a file until it has been quiet this long -- a file still
    # being copied into the folder would otherwise be ingested half-written.
    min_file_age_seconds: float = 1.0


MODEL = ModelConfig()
TRAIN = TrainingConfig()
SAMPLING = SamplingConfig()
INGEST = IngestionConfig()


# ---------------------------------------------------------------------------
# Capacity planning
# ---------------------------------------------------------------------------

# Approximate tokens of training data per parameter for a model that learns
# language rather than memorizing its corpus. Derived from compute-optimal
# scaling results (Hoffmann et al., 2022); treat it as an order-of-magnitude
# guide, not a precise target.
HEALTHY_TOKENS_PER_PARAMETER = 20


def estimate_parameters(cfg: ModelConfig = MODEL) -> int:
    """Parameter count implied by a config, without building the model."""
    embedding = cfg.vocab_size * cfg.d_model          # tied with the output head
    positional = cfg.context_length * cfg.d_model
    attention = 4 * cfg.d_model * cfg.d_model         # Q, K, V, and output projections
    feed_forward = 2 * cfg.d_model * cfg.d_ff
    layer_norms = 4 * cfg.d_model
    per_layer = attention + feed_forward + layer_norms
    return embedding + positional + cfg.n_layers * per_layer


def describe_data_budget(corpus_tokens: int, cfg: ModelConfig = MODEL) -> str:
    """Report whether a corpus is large enough for a model of this size.

    Worth running before a long training job. A model with far more
    parameters than training tokens will reproduce its corpus verbatim, and
    that shows up here as a ratio far below HEALTHY_TOKENS_PER_PARAMETER --
    long before it shows up as disappointing generated text.
    """
    params = estimate_parameters(cfg)
    ratio = corpus_tokens / params if params else 0.0
    wanted = params * HEALTHY_TOKENS_PER_PARAMETER

    lines = [
        f"model parameters      : {params:,}",
        f"corpus tokens         : {corpus_tokens:,}",
        f"tokens per parameter  : {ratio:.2f}  (healthy is ~{HEALTHY_TOKENS_PER_PARAMETER})",
    ]
    if ratio >= HEALTHY_TOKENS_PER_PARAMETER:
        lines.append("verdict               : corpus is large enough for this model size.")
    elif ratio >= 1:
        lines.append(
            "verdict               : under-fed. Expect noticeable verbatim reuse; "
            f"about {wanted:,} tokens would be healthy."
        )
    else:
        shrink = max(1, int(corpus_tokens / HEALTHY_TOKENS_PER_PARAMETER))
        lines.append(
            "verdict               : severely under-fed. The model has more parameters "
            "than training tokens, so memorizing the corpus is its cheapest way to "
            "reduce loss.\n"
            f"                        Either grow the corpus to ~{wanted:,} tokens, "
            f"or shrink the model to ~{shrink:,} parameters."
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

def _default_device() -> str:
    """Pick the fastest backend actually present.

    This was hardcoded to "cpu", which left an Apple-silicon GPU (MPS) or a
    CUDA card completely idle unless you knew to set the environment
    variable -- measured at ~2.9x on training throughput here. The torch
    import is deferred so config stays importable in environments where
    torch isn't installed yet (the fetch/validate commands don't need it).
    """
    override = os.environ.get("PATTERN_LEARNER_DEVICE")
    if override:
        return override
    try:
        import torch
    except Exception:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = _default_device()
