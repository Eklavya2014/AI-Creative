"""
Turns the flat corpus file into fixed-length (context_length + 1) training
chunks: input = chunk[:-1], target = chunk[1:] -- the standard "predict the
next token everywhere in the window" objective a decoder-only transformer
is trained on. Every position in the sequence is simultaneously a
training example (predict token i+1 from tokens <= i), which is what makes
transformer pretraining so sample-efficient compared to, say, a
classifier that only gets one label per example.

Three things make this cheap enough to re-run constantly, which matters
because continual learning calls it every few ingested documents:

  1. **The tokenized corpus is cached on disk** next to the corpus file and
     keyed by (corpus size, corpus mtime, tokenizer identity). Re-running
     training on an unchanged corpus reloads an .npy in milliseconds instead
     of re-running BPE over every megabyte. The key includes the tokenizer,
     so a tokenizer retrain correctly invalidates it.
  2. **Encoding is batched and multithreaded.** `encode_batch` on paragraph
     chunks lets the Rust tokenizers library use all cores; encoding one
     giant string is single-threaded by construction.
  3. **Batches are gathered directly out of the flat token tensor** via
     `sample_batch`, rather than going through DataLoader's per-item
     __getitem__ + collate. At these sequence lengths the Python overhead
     per item was a significant share of step time on CPU.

Token ids are held as int32 rather than int64: the corpus tensor is the
largest single allocation here, and halving it halves the memory traffic of
every gather. Batches are cast to int64 on the way out, which is what the
embedding and cross-entropy kernels require.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import pattern_learner.config as config
from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer

logger = logging.getLogger("pattern_learner.dataset")

# Paragraph-ish chunks handed to encode_batch. Big enough that per-call
# overhead is negligible, small enough to give every worker thread work.
_ENCODE_CHUNK_CHARS = 250_000


def _cache_paths(corpus_path: Path) -> tuple[Path, Path]:
    return (
        corpus_path.with_name(corpus_path.stem + ".tokens.npy"),
        corpus_path.with_name(corpus_path.stem + ".tokens.json"),
    )


def _cache_key(corpus_path: Path, tokenizer: PatternTokenizer) -> str:
    stat = corpus_path.stat()
    parts = [str(stat.st_size), str(stat.st_mtime_ns), str(tokenizer.vocab_size)]
    tok_path = getattr(tokenizer, "source_path", None)
    if tok_path is not None and Path(tok_path).exists():
        tok_stat = Path(tok_path).stat()
        parts += [str(tok_stat.st_size), str(tok_stat.st_mtime_ns)]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def _split_for_encoding(text: str, size: int = _ENCODE_CHUNK_CHARS) -> list[str]:
    """Split at paragraph boundaries so chunked encoding stays equivalent to
    encoding the whole string (BPE merges never span a blank line here)."""
    if len(text) <= size:
        return [text] if text else []
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            brk = text.rfind("\n\n", start + size // 2, end)
            if brk != -1:
                end = brk + 2
        chunks.append(text[start:end])
        start = end
    return chunks


def load_corpus_ids(tokenizer: PatternTokenizer, corpus_path: Path,
                     use_cache: bool = True) -> np.ndarray:
    """Tokenize the corpus, reusing the on-disk cache when it's still valid."""
    npy_path, meta_path = _cache_paths(corpus_path)
    key = _cache_key(corpus_path, tokenizer)

    if use_cache and npy_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("key") == key:
                ids = np.load(npy_path, mmap_mode=None)
                logger.info("loaded %d cached tokens from %s", len(ids), npy_path.name)
                return ids
        except Exception as exc:  # a corrupt cache must never be fatal
            logger.warning("token cache unreadable (%s); re-tokenizing", exc)

    text = corpus_path.read_text(encoding="utf-8", errors="ignore")
    # The Rust tokenizer parallelizes encode_batch across threads; it warns
    # (and disables itself) unless this is set explicitly.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    pieces = _split_for_encoding(text)
    if len(pieces) > 1:
        encoded = tokenizer.encode_batch(pieces, add_special_tokens=False)
        ids_list: list[int] = []
        for seq in encoded:
            ids_list.extend(seq)
    else:
        ids_list = tokenizer.encode(text, add_special_tokens=False)

    dtype = np.int32 if tokenizer.vocab_size < 2**31 else np.int64
    ids = np.asarray(ids_list, dtype=dtype)

    if use_cache:
        try:
            np.save(npy_path, ids)
            meta_path.write_text(json.dumps({"key": key, "n_tokens": int(len(ids))}))
        except OSError as exc:
            logger.warning("could not write token cache: %s", exc)
    return ids


class CorpusDataset(Dataset):
    def __init__(self, tokenizer: PatternTokenizer, context_length: int | None = None,
                 corpus_path=None, use_cache: bool = True):
        # Resolved against the config module at call time (not bound as a
        # default parameter value at import time) so callers -- including
        # tests -- can point this at a different corpus/context length by
        # patching pattern_learner.config, without needing every call site
        # to pass them explicitly.
        context_length = context_length if context_length is not None else config.MODEL.context_length
        corpus_path = corpus_path if corpus_path is not None else config.CORPUS_FILE

        ids = load_corpus_ids(tokenizer, Path(corpus_path), use_cache=use_cache)
        self.context_length = context_length
        self.ids = torch.from_numpy(np.ascontiguousarray(ids))

        n_chunks = max(0, (len(self.ids) - 1) // context_length)
        if n_chunks == 0:
            raise ValueError(
                f"corpus has only {len(self.ids)} tokens -- need at least "
                f"{context_length + 1} to form one training example"
            )
        self.n_chunks = n_chunks
        # Number of distinct start positions for a full window. With random
        # offsets the model can see any window, not just the ones that happen
        # to land on a multiple of context_length.
        self.n_positions = max(1, len(self.ids) - context_length - 1)

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.context_length
        chunk = self.ids[start : start + self.context_length + 1].long()
        return chunk[:-1], chunk[1:]

    def sample_batch(self, batch_size: int, device: str | torch.device = "cpu",
                      generator: torch.Generator | None = None,
                      random_offsets: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather a whole batch in one indexing op.

        `random_offsets=False` restricts starts to context_length boundaries,
        reproducing the original fixed-chunk behaviour exactly.
        """
        t = self.context_length
        if random_offsets:
            starts = torch.randint(0, self.n_positions, (batch_size,), generator=generator)
        else:
            starts = torch.randint(0, self.n_chunks, (batch_size,), generator=generator) * t

        idx = starts.unsqueeze(1) + torch.arange(t + 1).unsqueeze(0)
        window = self.ids[idx].long()               # (batch, t+1)
        x = window[:, :-1].contiguous()
        y = window[:, 1:].contiguous()
        if str(device) != "cpu":
            # non_blocking only does anything for pinned CUDA transfers, but
            # it's harmless elsewhere.
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
        return x, y
