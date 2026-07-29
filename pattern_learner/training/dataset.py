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


class CorpusDataset(Dataset):
    def __init__(
        self,
        tokenizer: PatternTokenizer,
        context_length: int | None = None,
        corpus_path=None,
        split: str = "all",
        val_fraction: float = 0.1,
    ):
        # Resolved against the config module at call time rather than bound
        # as default parameter values at import time, so callers and tests
        # can repoint them by patching pattern_learner.config.
        context_length = context_length if context_length is not None else config.MODEL.context_length
        corpus_path = corpus_path if corpus_path is not None else config.CORPUS_FILE

        text = corpus_path.read_text(encoding="utf-8", errors="ignore")
        ids = _encode_in_chunks(tokenizer, text)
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

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.context_length
        chunk = self.ids[start : start + self.context_length + 1]
        return chunk[:-1], chunk[1:]
