"""
Copy-rate measurement: how much of what the model generates is verbatim
training text?

This exists because "it's just copying the files" is the single most
important failure mode of a small language model, and eyeballing output is
a terrible way to detect it. A model that has memorized its corpus can look
impressively fluent while producing nothing it did not read.

The measurement is direct: slide an n-gram window over the generated text
and count how many of those n-grams appear verbatim in the training corpus.

  copy_rate    -- fraction of generated n-grams found in the corpus
  novelty      -- 1 - copy_rate
  longest_copy -- longest run of consecutive words lifted verbatim

Interpreting the numbers, honestly:

  - Some overlap is expected and correct. Common phrases ("one of the most",
    "is a type of") appear in any English text. A copy rate near zero at
    n=8 would suggest incoherence, not creativity.
  - What indicates memorization is long verbatim runs. A `longest_copy` of
    30+ words means the model reproduced a passage, not a phrase.
  - The honest threshold: at n=8, a copy rate above ~0.5 means most of what
    you are reading was retrieved rather than composed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


def _words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _ngrams(words: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


@dataclass
class NoveltyReport:
    n: int
    total_ngrams: int
    copied_ngrams: int
    longest_copy_run: int
    longest_copy_text: str

    @property
    def copy_rate(self) -> float:
        return self.copied_ngrams / self.total_ngrams if self.total_ngrams else 0.0

    @property
    def novelty(self) -> float:
        return 1.0 - self.copy_rate

    def verdict(self) -> str:
        if self.total_ngrams == 0:
            return "too short to judge"
        if self.longest_copy_run >= 30:
            return "MEMORIZED -- reproduced a long passage verbatim"
        if self.copy_rate > 0.5:
            return "MOSTLY COPIED -- most n-grams came straight from the corpus"
        if self.copy_rate > 0.25:
            return "PARTLY COPIED -- noticeable verbatim reuse"
        return "MOSTLY NOVEL -- word sequences are largely the model's own"


class CorpusIndex:
    """Holds the training corpus's n-grams for fast verbatim lookup."""

    def __init__(self, corpus_text: str, n: int = 8):
        self.n = n
        self.words = _words(corpus_text)
        self.ngram_set = set(_ngrams(self.words, n))
        # A separate word-level index supports measuring the longest
        # verbatim run, which n-gram membership alone cannot tell us.
        self.word_ngrams: dict[int, set[tuple[str, ...]]] = {n: self.ngram_set}

    def contains(self, gram: tuple[str, ...]) -> bool:
        size = len(gram)
        if size not in self.word_ngrams:
            self.word_ngrams[size] = set(_ngrams(self.words, size))
        return gram in self.word_ngrams[size]

    def longest_verbatim_run(self, generated: str, cap: int = 60) -> tuple[int, str]:
        """Length (in words) of the longest generated span that appears
        verbatim in the corpus."""
        gen_words = _words(generated)
        best_len, best_text = 0, ""
        for start in range(len(gen_words)):
            # Grow the span while it still occurs in the corpus. Starting
            # each probe at the current best length avoids re-checking
            # spans that cannot improve the answer.
            length = best_len + 1
            while start + length <= len(gen_words) and length <= cap:
                span = tuple(gen_words[start : start + length])
                if not self.contains(span):
                    break
                best_len, best_text = length, " ".join(span)
                length += 1
        return best_len, best_text


def measure_novelty(generated: str, index: CorpusIndex) -> NoveltyReport:
    gen_words = _words(generated)
    grams = _ngrams(gen_words, index.n)
    copied = sum(1 for g in grams if g in index.ngram_set)
    run_len, run_text = index.longest_verbatim_run(generated)
    return NoveltyReport(
        n=index.n,
        total_ngrams=len(grams),
        copied_ngrams=copied,
        longest_copy_run=run_len,
        longest_copy_text=run_text,
    )
