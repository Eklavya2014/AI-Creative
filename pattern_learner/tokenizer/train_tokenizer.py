"""
Trains a byte-level BPE tokenizer (same family as GPT-2/GPT-3) on the
accumulated corpus. Byte-level BPE is used specifically because it can
never hit an "unknown token" -- any Unicode text, in any language, decomposes
to bytes it has seen, which matters a lot for a system meant to keep
ingesting arbitrary PDFs indefinitely.

The tokenizer is retrained from scratch periodically (see
INGEST.retrain_tokenizer_every_n_docs) rather than incrementally updated:
BPE merge tables aren't naturally incremental, and retraining on a growing
corpus is cheap (seconds) compared to model training.
"""
from __future__ import annotations

import logging
from pathlib import Path

from pattern_learner.config import CORPUS_FILE, MODEL, TOKENIZER_PATH

logger = logging.getLogger("pattern_learner.tokenizer")

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]


def train_tokenizer(corpus_path: Path = CORPUS_FILE, vocab_size: int = MODEL.vocab_size,
                     out_path: Path = TOKENIZER_PATH) -> None:
    from tokenizers import ByteLevelBPETokenizer

    if not corpus_path.exists() or corpus_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"corpus file {corpus_path} is empty -- ingest some documents first"
        )

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=[str(corpus_path)],
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    logger.info("trained tokenizer -> %s (vocab_size=%d)", out_path, vocab_size)
