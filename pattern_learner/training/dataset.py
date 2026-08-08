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

Training windows are drawn at random offsets (`TrainingConfig.random_offsets`)
rather than only at multiples of context_length. Cutting the corpus at fixed
boundaries makes every window that straddles one permanently invisible: at a
256-token context the model only ever sees 1 of every 256 possible windows,
and it sees those same ones on every epoch. Random offsets cost nothing per
step -- the same number of tokens is read -- and turn a few thousand distinct
training windows into effectively the whole corpus, which is the difference
between memorizing a fixed set of passages and learning the text. Validation
deliberately keeps the fixed boundaries so its loss stays comparable across
evaluations.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.data import Dataset

import pattern_learner.config as config
from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer


# Characters per tokenizer call. The Rust tokenizer allocates substantial
# temporary state per call, so encoding a multi-megabyte string in one go
# can exhaust memory and get the process killed with no traceback -- which
# is exactly what happened on a 42 MB corpus. Chunking bounds peak memory
# without changing the resulting token sequence, because chunk boundaries
# are placed at newlines where BPE merges do not span.
_ENCODE_CHUNK_CHARS = 1_000_000


def _split_for_encoding(text: str, chunk_chars: int = _ENCODE_CHUNK_CHARS) -> list[str]:
    """Cut the corpus into chunk_chars-sized pieces at newline boundaries."""
    if len(text) <= chunk_chars:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        if end < len(text):
            # Prefer a newline boundary so a chunk never splits a word.
            newline = text.rfind("\n", start, end)
            if newline > start:
                end = newline + 1
        chunks.append(text[start:end])
        start = end
    return chunks


def _encode_in_chunks(tokenizer, text: str, chunk_chars: int = _ENCODE_CHUNK_CHARS) -> list[int]:
    """Tokenize a large corpus without holding the whole encoding in memory at once.

    Chunks are handed to `encode_batch` rather than encoded one at a time:
    the Rust tokenizers library runs a batch across a thread pool, while
    repeated `encode` calls are single-threaded by construction. Splitting
    at newlines keeps the result identical to encoding the whole string,
    because BPE merges never span a line break here.
    """
    pieces = _split_for_encoding(text, chunk_chars)
    if not pieces:
        return []
    if len(pieces) == 1:
        return tokenizer.encode(pieces[0], add_special_tokens=False)

    # The Rust tokenizer disables its own parallelism (with a warning) unless
    # this is set explicitly.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    ids: list[int] = []
    for seq in tokenizer.encode_batch(pieces, add_special_tokens=False):
        ids.extend(seq)
    return ids


def _cache_path(corpus_path) -> "Path":
    return corpus_path.with_suffix(corpus_path.suffix + ".tokens.npy")


def _load_or_build_token_cache(tokenizer: PatternTokenizer, corpus_path):
    """Return the corpus as a token array, encoding it at most once.

    Encoding the full corpus costs about a gigabyte of peak memory and a
    minute of CPU. `train()` builds CorpusDataset twice -- once for the
    training split and once for validation -- and doing that work twice
    concurrently was enough to exhaust memory and get the process killed
    silently on a 42 MB corpus.

    The cache is keyed on the corpus's size and modification time plus the
    tokenizer's identity, so it is rebuilt automatically whenever either
    changes and can never serve tokens from a stale pairing.

    Tokenizer identity is the tokenizer *file's* size and mtime, not just
    its vocab_size: retraining the tokenizer on a grown corpus produces
    completely different merges at the same vocab_size, so keying on the
    size alone would happily serve tokens encoded by the previous
    tokenizer -- ids that now mean different words.
    """
    import numpy as np

    cache = _cache_path(corpus_path)
    stat = corpus_path.stat()
    sig_parts = [stat.st_size, int(stat.st_mtime), tokenizer.vocab_size]

    tok_path = getattr(tokenizer, "source_path", None)
    if tok_path is not None and Path(tok_path).exists():
        tok_stat = Path(tok_path).stat()
        sig_parts += [tok_stat.st_size, int(tok_stat.st_mtime)]
    else:
        sig_parts += [0, 0]
    signature = np.array(sig_parts, dtype=np.int64)
    n_sig = len(sig_parts)

    if cache.exists():
        try:
            stored = np.load(cache, allow_pickle=False)
            if stored.shape[0] >= n_sig and np.array_equal(stored[:n_sig], signature):
                return stored[n_sig:].astype(np.int64, copy=False)
        except (ValueError, OSError):
            pass  # unreadable or truncated cache: rebuild below

    text = corpus_path.read_text(encoding="utf-8", errors="ignore")
    ids = _encode_in_chunks(tokenizer, text)
    del text  # release the 42 MB source before allocating the array

    array = np.asarray(ids, dtype=np.int64)
    del ids
    try:
        np.save(cache, np.concatenate([signature, array]))
    except OSError:
        pass  # a read-only workspace is not a reason to fail training
    return array


class CorpusDataset(Dataset):
    def __init__(
        self,
        tokenizer: PatternTokenizer,
        context_length: int | None = None,
        corpus_path=None,
        split: str = "all",
        val_fraction: float = 0.1,
        random_offsets: bool | None = None,
        generator: torch.Generator | None = None,
    ):
        # Resolved against the config module at call time rather than bound
        # as default parameter values at import time, so callers and tests
        # can repoint them by patching pattern_learner.config.
        context_length = context_length if context_length is not None else config.MODEL.context_length
        corpus_path = corpus_path if corpus_path is not None else config.CORPUS_FILE

        ids = _load_or_build_token_cache(tokenizer, corpus_path)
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
        self.n_chunks = end_chunk - start_chunk
        start_token = start_chunk * context_length
        end_token = end_chunk * context_length + 1
        self.ids = torch.tensor(ids[start_token:end_token], dtype=torch.long)

        # Random offsets are a training-time device only. Validation must
        # score the same windows on every evaluation, or the number moves
        # for reasons that have nothing to do with the model and early
        # stopping ends up reacting to sampling noise.
        if random_offsets is None:
            random_offsets = bool(getattr(config.TRAIN, "random_offsets", False))
        self.random_offsets = bool(random_offsets) and split != "val"
        self._generator = generator
        # Largest start index that still leaves a full window plus its
        # shifted target. Fixed-boundary indexing only ever reaches
        # (n_chunks - 1) * context_length, so this exposes the windows that
        # straddle a chunk boundary -- with a 256-token context that is
        # roughly 255 of every 256 possible windows the corpus contains,
        # and they were previously unreachable.
        self._max_start = max(0, self.ids.numel() - context_length - 1)

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.random_offsets and self._max_start > 0:
            start = int(torch.randint(
                self._max_start + 1, (1,), generator=self._generator
            ).item())
        else:
            start = idx * self.context_length
        chunk = self.ids[start : start + self.context_length + 1]
        return chunk[:-1], chunk[1:]
