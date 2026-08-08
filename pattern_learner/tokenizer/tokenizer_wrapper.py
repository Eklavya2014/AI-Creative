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
        # Recorded so the dataset's token cache can key on tokenizer identity
        # and invalidate itself when the tokenizer is retrained.
        self.source_path = path
        self.pad_id = self._tok.token_to_id("<|pad|>")
        self.bos_id = self._tok.token_to_id("<|bos|>")
        self.eos_id = self._tok.token_to_id("<|eos|>")
        self.unk_id = self._tok.token_to_id("<|unk|>")

        # Dialogue role tokens. These are None for a tokenizer trained
        # before the interaction format existed, so every caller must treat
        # a missing id as "this tokenizer predates dialogues" rather than
        # assuming it's present -- retraining the tokenizer adds them.
        from pattern_learner.interaction.format import END_TURN_TOKEN, ROLE_TOKENS

        self.role_ids: dict[str, int] = {}
        for role, token in ROLE_TOKENS.items():
            token_id = self._tok.token_to_id(token)
            if token_id is not None:
                self.role_ids[role] = token_id
        self.end_turn_id = self._tok.token_to_id(END_TURN_TOKEN)

    @property
    def supports_dialogue(self) -> bool:
        """True when this tokenizer knows the dialogue role tokens."""
        return self.end_turn_id is not None and bool(self.role_ids)

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = self._tok.encode(text).ids
        if add_special_tokens:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def encode_batch(self, texts: list[str], add_special_tokens: bool = True) -> list[list[int]]:
        """Encode many strings at once.

        The underlying Rust tokenizer runs this across a thread pool, so it
        is substantially faster than looping over `encode` -- which is why
        the dataset splits the corpus into chunks before encoding it.
        """
        encodings = self._tok.encode_batch(texts)
        if not add_special_tokens:
            return [e.ids for e in encodings]
        return [[self.bos_id] + e.ids + [self.eos_id] for e in encodings]

    def decode(self, ids: list[int]) -> str:
        # Strip special tokens before decoding so generated text is clean.
        specials = {self.pad_id, self.bos_id, self.eos_id}
        ids = [i for i in ids if i not in specials]
        return self._tok.decode(ids)
