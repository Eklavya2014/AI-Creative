"""
Thin wrapper around the trained ByteLevelBPETokenizer giving the rest of
the codebase a small, stable interface: encode(text) -> ids,
decode(ids) -> text, plus the special token ids the model needs
(pad/bos/eos) for batching and generation.
"""
from __future__ import annotations

from pathlib import Path

import pattern_learner.config as config


class PatternTokenizer:
    def __init__(self, path: Path | None = None):
        from tokenizers import Tokenizer

        # Resolved at call time against the config module, not bound as a
        # default parameter value at import time -- see dataset.py for why
        # that distinction matters.
        path = path if path is not None else config.TOKENIZER_PATH

        if not path.exists():
            raise FileNotFoundError(
                f"no tokenizer at {path} -- run `python -m pattern_learner.cli train-tokenizer` first"
            )
        self._tok = Tokenizer.from_file(str(path))
        self.pad_id = self._tok.token_to_id("<|pad|>")
        self.bos_id = self._tok.token_to_id("<|bos|>")
        self.eos_id = self._tok.token_to_id("<|eos|>")
        self.unk_id = self._tok.token_to_id("<|unk|>")

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = self._tok.encode(text).ids
        if add_special_tokens:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int]) -> str:
        # Strip special tokens before decoding so generated text is clean.
        specials = {self.pad_id, self.bos_id, self.eos_id}
        ids = [i for i in ids if i not in specials]
        return self._tok.decode(ids)
