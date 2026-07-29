"""
Turns raw ingested text into statistical grammar knowledge using spaCy's
POS tagging and dependency parsing, then writes it to the knowledge base.

Four kinds of pattern are learned per sentence:

  - POS n-grams (bigrams and trigrams of coarse part-of-speech tags):
    which tag sequences actually occur in real English. DET-ADJ-NOUN
    ("the quiet room") is common; VERB-VERB-VERB is not.
  - Dependency triples (head POS -> relation -> child POS): the syntactic
    relationships spaCy's parser assigns, e.g. (VERB, nsubj, NOUN) for
    "the dog barks".
  - Whole-sentence POS-shape templates: a coarse skeleton of a sentence's
    tag sequence, capturing common sentence shapes rather than just local
    windows.
  - Vocabulary with parts of speech: which words appear as which POS, and
    how often.

Everything is counted in memory for the whole document and written with a
single `bulk_merge_counts` call. Doing one database round trip per
observation (the previous design) made ingesting a megabyte of text take
longer than training the model on it.

spaCy's small English pipeline is used because it is fast enough to run on
every ingested document on modest hardware and accurate enough for
corpus-level statistics, which is a much lower bar than per-sentence
correctness.
"""
from __future__ import annotations

import logging
from collections import Counter

from pattern_learner.grammar import store

logger = logging.getLogger("pattern_learner.grammar_extractor")

_nlp = None

# spaCy's parser is O(n) but with a large constant, and its default
# max_length guard exists to avoid enormous memory spikes. We chunk long
# documents rather than raising the limit.
_CHUNK_CHARS = 80_000


def get_nlp():
    """Load the spaCy pipeline once per process, shared by every caller.

    NER is disabled -- nothing consumes entities and it is a large fraction
    of the pipeline's runtime -- but the lemmatizer is kept. The
    comprehension extractor stores facts in lemma form, and loading a
    second pipeline just to add lemmas would double both memory use and
    parse time across a large corpus.

    Raises a clear, actionable error if the model is absent rather than
    surfacing spaCy's internal OSError. Nothing here touches the network at
    run time: the model is a locally installed package, so once it is
    present the whole system runs fully offline.
    """
    global _nlp
    if _nlp is None:
        try:
            import spacy
        except ImportError as exc:
            raise RuntimeError(
                "spaCy is not installed. Install it with:\n"
                "    pip install -r requirements.txt"
            ) from exc
        try:
            _nlp = spacy.load("en_core_web_sm", disable=["ner"])
        except OSError as exc:
            raise RuntimeError(
                "The English model 'en_core_web_sm' is not installed. It is a one-time "
                "download; after that the system needs no network access:\n"
                "    python -m spacy download en_core_web_sm"
            ) from exc
    return _nlp


def _chunk_text(text: str, size: int = _CHUNK_CHARS) -> list[str]:
    """Split on paragraph boundaries where possible so sentences are not
    cut in half, falling back to a hard split for pathological input."""
    if len(text) <= size:
        return [text]

    chunks, current = [], []
    current_len = 0
    for paragraph in text.split("\n\n"):
        para_len = len(paragraph) + 2
        if current_len + para_len > size and current:
            chunks.append("\n\n".join(current))
            current, current_len = [], 0
        if para_len > size:
            # A single paragraph larger than the chunk size: hard-split it.
            for i in range(0, len(paragraph), size):
                chunks.append(paragraph[i : i + size])
            continue
        current.append(paragraph)
        current_len += para_len
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _ngrams(tags: list[str], n: int) -> list[str]:
    return ["|".join(tags[i : i + n]) for i in range(len(tags) - n + 1)]


def learn_from_text(text: str, source: str = "", max_chars: int | None = None) -> dict:
    """Parse `text` and merge its grammar statistics into the database.

    `max_chars` optionally caps how much of a very large document is
    analysed; None means analyse all of it. Returns a summary dict.
    """
    store.ensure_seeded()
    nlp = get_nlp()

    if max_chars is not None:
        text = text[:max_chars]

    ngram_counts: Counter[tuple[int, str]] = Counter()
    dep_counts: Counter[tuple[str, str, str]] = Counter()
    template_counts: Counter[str] = Counter()
    vocab_counts: Counter[tuple[str, str]] = Counter()
    examples: dict[str, str] = {}
    sentence_count = 0

    for chunk in _chunk_text(text):
        doc = nlp(chunk)
        for sent in doc.sents:
            tokens = [t for t in sent if not t.is_space]
            if len(tokens) < 2:
                continue
            sentence_count += 1
            tags = [t.pos_ for t in tokens]

            for n in (2, 3):
                for gram in _ngrams(tags, n):
                    ngram_counts[(n, gram)] += 1

            # Coarse whole-sentence shape, truncated so that unusually long
            # sentences do not each become a unique single-use template.
            shape = "|".join(tags[:12])
            template_counts[shape] += 1
            examples.setdefault(f"tpl:{shape}", sent.text.strip()[:200])

            for token in tokens:
                # Compare by index, not identity: spaCy builds a fresh Token
                # proxy on every attribute access, so `token.head is token`
                # is False even for a ROOT token that is its own head. Using
                # `is` here recorded a bogus self-dependency for every root.
                if token.head.i != token.i:
                    key = (token.head.pos_, token.dep_, token.pos_)
                    dep_counts[key] += 1
                    examples.setdefault(
                        f"dep:{key[0]}:{key[1]}:{key[2]}",
                        f"{token.head.text} -{token.dep_}-> {token.text}",
                    )
                if token.is_alpha:
                    vocab_counts[(token.text.lower(), token.pos_)] += 1

    store.bulk_merge_counts(
        pos_ngrams=dict(ngram_counts),
        dependencies=dict(dep_counts),
        templates=dict(template_counts),
        vocabulary=dict(vocab_counts),
        examples=examples,
        sentences_seen=sentence_count,
    )

    summary = {
        "sentences": sentence_count,
        "ngrams": sum(ngram_counts.values()),
        "dependencies": sum(dep_counts.values()),
        "vocabulary": len(vocab_counts),
    }
    logger.info(
        "grammar: learned from %s (%d sentences, %d ngrams, %d deps, %d vocab types)",
        source or "<text>", summary["sentences"], summary["ngrams"],
        summary["dependencies"], summary["vocabulary"],
    )
    return summary
