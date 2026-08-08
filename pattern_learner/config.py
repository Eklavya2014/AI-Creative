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
PROCESSED_DIR = ROOT_DIR / "data" / "processed"     # extracted plain text lives here
CORPUS_FILE = ROOT_DIR / "data" / "corpus.txt"      # flat concatenation used for training
STATE_DB = ROOT_DIR / "data" / "ingestion_state.sqlite3"

CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
TOKENIZER_PATH = CHECKPOINT_DIR / "tokenizer.json"
MODEL_CHECKPOINT = CHECKPOINT_DIR / "model.pt"
TRAINING_LOG = ROOT_DIR / "logs" / "training_log.jsonl"

GRAMMAR_DB = ROOT_DIR / "grammar_db" / "grammar.sqlite3"

for d in (INCOMING_DIR, PROCESSED_DIR, CHECKPOINT_DIR, GRAMMAR_DB.parent, TRAINING_LOG.parent):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    vocab_size: int = 8000          # matches the trained BPE tokenizer
    context_length: int = 256       # max tokens of self-attention context
    d_model: int = 256              # embedding / residual stream width
    n_layers: int = 6               # number of transformer blocks
    n_heads: int = 8                # self-attention heads (d_model must be divisible by this)
    d_ff: int = 1024                # feed-forward inner dimension
    dropout: float = 0.1
    tie_weights: bool = True        # tie input embedding and output projection


@dataclass
class TrainingConfig:
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 200
    max_steps_per_run: int = 2000   # one "continual learning" pass caps out here
    grad_clip: float = 1.0
    checkpoint_every: int = 200
    seed: int = 1337

    # --- throughput knobs ---------------------------------------------------
    # Checkpointing is a full serialize-and-fsync of the model + optimizer.
    # At the default checkpoint_every it is a rounding error; if you drop
    # that to every few steps on a big model it stops being one.
    num_threads: int = 0             # 0 = leave torch's default thread count
    # bfloat16 autocast on CPU is a solid speedup on AVX-512 / recent ARM,
    # but is arch-dependent enough that it stays opt-in.
    amp: bool = False
    # Sample training windows at random offsets instead of only at fixed
    # context_length boundaries. Same cost per step, strictly more of the
    # corpus visible to the model (a chunk boundary otherwise permanently
    # hides every window that straddles it).
    random_offsets: bool = True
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
    supported_extensions: tuple = (".pdf", ".txt", ".md")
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


def _default_device() -> str:
    """Pick the fastest backend actually present.

    Previously hardcoded "cpu", which meant this system left an Apple-silicon
    GPU (MPS) or a CUDA card completely idle unless you knew to set the env
    var. Import of torch is deferred so that config stays importable in
    environments where torch isn't installed yet.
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
