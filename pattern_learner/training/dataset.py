"""
Turns the flat corpus file into fixed-length (context_length + 1) training
chunks: input = chunk[:-1], target = chunk[1:] -- the standard "predict the
next token everywhere in the window" objective a decoder-only transformer
is trained on. Every position in the sequence is simultaneously a
training example (predict token i+1 from tokens <= i), which is what makes
transformer pretraining so sample-efficient compared to, say, a
classifier that only gets one label per example.
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

import pattern_learner.config as config
from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer


class CorpusDataset(Dataset):
    def __init__(self, tokenizer: PatternTokenizer, context_length: int | None = None,
                 corpus_path=None):
        # Resolved against the config module at call time (not bound as a
        # default parameter value at import time) so callers -- including
        # tests -- can point this at a different corpus/context length by
        # patching pattern_learner.config, without needing every call site
        # to pass them explicitly.
        context_length = context_length if context_length is not None else config.MODEL.context_length
        corpus_path = corpus_path if corpus_path is not None else config.CORPUS_FILE

        text = corpus_path.read_text(encoding="utf-8", errors="ignore")
        ids = tokenizer.encode(text, add_special_tokens=False)
        self.context_length = context_length
        self.ids = torch.tensor(ids, dtype=torch.long)

        n_chunks = max(0, (len(self.ids) - 1) // context_length)
        if n_chunks == 0:
            raise ValueError(
                f"corpus has only {len(self.ids)} tokens -- need at least "
                f"{context_length + 1} to form one training example"
            )
        self.n_chunks = n_chunks

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.context_length
        chunk = self.ids[start : start + self.context_length + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y
