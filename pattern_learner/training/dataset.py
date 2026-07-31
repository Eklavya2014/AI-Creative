"""
Turns the flat corpus file into fixed-length (context_length + 1) training
chunks: input = chunk[:-1], target = chunk[1:] -- the standard "predict the
next token at every position" objective a decoder-only transformer is
trained on. Every position in the window is simultaneously a training
example, which is what makes transformer pretraining far more
sample-efficient than a model that gets one label per example.

The corpus is split into train and validation portions by taking a
contiguous tail for validation rather than a random sample of chunks.
Random chunk selection would place validation text immediately adjacent to
training text from the same document, and with a corpus this small the
model can memorize its way across that boundary -- making validation loss
look far better than the model's actual ability to generalize.
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch.utils.data import Dataset

import pattern_learner.config as config
from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer

logger = logging.getLogger("pattern_learner.dataset")


# Characters per tokenizer call. The Rust tokenizer allocates substantial
# temporary state per call, so encoding a multi-megabyte string in one go
# can exhaust memory and get the process killed with no traceback -- which
# is exactly what happened on a 42 MB corpus. Chunking bounds peak memory
# without changing the resulting token sequence, because chunk boundaries
# are placed at newlines where BPE merges do not span.
_ENCODE_CHUNK_CHARS = 1_000_000


def _encode_in_chunks(tokenizer, text: str, chunk_chars: int = _ENCODE_CHUNK_CHARS) -> list[int]:
    """Tokenize a large corpus without holding the whole encoding in memory at once."""
    if len(text) <= chunk_chars:
        return tokenizer.encode(text, add_special_tokens=False)

    ids: list[int] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        if end < len(text):
            # Prefer a newline boundary so a chunk never splits a word.
            newline = text.rfind("\n", start, end)
            if newline > start:
                end = newline + 1
        ids.extend(tokenizer.encode(text[start:end], add_special_tokens=False))
        start = end
    return ids


def _cache_path(corpus_path: Path) -> Path:
    return corpus_path.with_suffix(corpus_path.suffix + ".tokens.npy")


def load_or_build_token_cache(tokenizer: PatternTokenizer, corpus_path: Path | None = None):
    """Return the corpus as a token array, encoding it at most once.

    Encoding the full corpus costs about a gigabyte of peak memory and a
    minute of CPU. `train()` builds CorpusDataset twice -- once for the
    training split and once for validation -- and doing that work twice
    concurrently was enough to exhaust memory and get the process killed
    silently on a 42 MB corpus. `cli status` used to re-encode the whole
    corpus from scratch on every call for the same reason this cache
    exists to avoid -- it now shares this same cache instead.

    The cache is keyed on the corpus's size and modification time plus the
    tokenizer's vocabulary size, so it is rebuilt automatically whenever
    either changes and can never serve tokens from a stale pairing.
    Modification time is stored at nanosecond resolution (st_mtime_ns): a
    whole-second truncation could make two distinct writes to the corpus
    within the same second collide on an unchanged signature, silently
    serving stale tokens with no error.
    """
    import numpy as np

    corpus_path = corpus_path if corpus_path is not None else config.CORPUS_FILE
    cache = _cache_path(corpus_path)
    stat = corpus_path.stat()
    signature = np.array(
        [stat.st_size, stat.st_mtime_ns, tokenizer.vocab_size], dtype=np.int64
    )

    if cache.exists():
        try:
            stored = np.load(cache, allow_pickle=False)
            if stored.shape[0] >= 3 and np.array_equal(stored[:3], signature):
                return stored[3:].astype(np.int64, copy=False)
        except (ValueError, OSError) as exc:
            logger.warning("token cache at %s is unreadable (%s); rebuilding", cache, exc)

    text = corpus_path.read_text(encoding="utf-8", errors="ignore")
    ids = _encode_in_chunks(tokenizer, text)
    del text  # release the 42 MB source before allocating the array

    array = np.asarray(ids, dtype=np.int64)
    del ids
    try:
        np.save(cache, np.concatenate([signature, array]))
    except OSError as exc:
        logger.warning("could not write token cache to %s (%s); continuing without it", cache, exc)
    return array


class CorpusDataset(Dataset):
    def __init__(
        self,
        tokenizer: PatternTokenizer,
        context_length: int | None = None,
        corpus_path=None,
        split: str = "all",
        val_fraction: float = 0.1,
        stride: int | None = None,
    ):
        # Resolved against the config module at call time rather than bound
        # as default parameter values at import time, so callers and tests
        # can repoint them by patching pattern_learner.config.
        context_length = context_length if context_length is not None else config.MODEL.context_length
        corpus_path = corpus_path if corpus_path is not None else config.CORPUS_FILE

        ids = load_or_build_token_cache(tokenizer, corpus_path)
        self.context_length = context_length

        total_chunks = max(0, (len(ids) - 1) // context_length)
        if total_chunks == 0:
            raise ValueError(
                f"corpus has only {len(ids)} tokens -- need at least "
                f"{context_length + 1} to form one training example"
            )

        if split == "all":
            start_chunk, end_chunk = 0, total_chunks
        else:
            n_val = max(1, int(total_chunks * val_fraction)) if total_chunks > 1 else 0
            n_train = total_chunks - n_val
            if split == "train":
                start_chunk, end_chunk = 0, max(1, n_train)
            elif split == "val":
                if n_val == 0:
                    raise ValueError(
                        "corpus is too small to hold out a validation split; "
                        "ingest more text or use split='all'"
                    )
                start_chunk, end_chunk = n_train, total_chunks
            else:
                raise ValueError(f"split must be 'all', 'train', or 'val', got {split!r}")

        self.split = split
        start_token = start_chunk * context_length
        end_token = end_chunk * context_length + 1
        self.ids = torch.tensor(ids[start_token:end_token], dtype=torch.long)

        # Stride between training windows. With stride == context_length the
        # windows are disjoint, which means the token at each window's start
        # is predicted from no context at all, the second from one token, and
        # so on -- averaging only half the context window across the corpus,
        # and leaving 12.5% of positions with fewer than 32 tokens of history.
        # A model trained that way is systematically practised at continuing
        # from nothing, which is exactly the regime that yields fluent-looking
        # word salad rather than sentences.
        #
        # Halving the stride overlaps consecutive windows, so every token is
        # seen once near a window start and again with substantial history.
        # This is the standard sliding-window evaluation/training stride used
        # for GPT-2-family models; the cost is 2x the windows for the same
        # corpus, which is cheap relative to what it buys.
        self.stride = max(1, context_length // 2) if stride is None else max(1, stride)
        usable = self.ids.numel() - (context_length + 1)
        self.n_chunks = max(1, usable // self.stride + 1) if usable >= 0 else 1

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        # Clamp so the final window never runs past the end of the split.
        max_start = self.ids.numel() - (self.context_length + 1)
        if max_start > 0:
            start = min(start, max_start)
        else:
            start = 0
        chunk = self.ids[start : start + self.context_length + 1]
        return chunk[:-1], chunk[1:]
