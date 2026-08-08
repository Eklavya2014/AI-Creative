"""
Turns raw ingested text into statistical grammar knowledge using spaCy's
POS tagging and dependency parsing, and writes the results into the
grammar knowledge base (grammar/store.py).

Three kinds of pattern are learned per sentence:

  - POS n-grams (bigrams & trigrams of coarse part-of-speech tags): "which
    tag sequences actually occur in real English" -- e.g. DET-ADJ-NOUN is
    common ("the quiet room"), VERB-VERB-VERB is not.
  - Dependency triples (head POS -> relation -> child POS): the syntactic
    relationships spaCy's parser assigns, e.g. (VERB, nsubj, NOUN) for
    "the dog barks".
  - Whole-sentence POS-shape templates: a coarse skeleton of an entire
    sentence's tag sequence, capturing common sentence "shapes" instead of
    just local windows.

spaCy's small English pipeline (en_core_web_sm) is used -- it's fast
enough to run on every ingested document on 2 CPU cores, and accurate
enough for corpus-level statistics (as opposed to needing state-of-the-art
per-sentence accuracy).

How this stays fast
-------------------
Two changes carry essentially all of the speedup over the naive version:

  1. **Counts are aggregated in memory, then written once.** Every pattern
     found in a document goes into a Counter; at the end we hand the whole
     thing to `store.bulk_upsert_counts` inside a single transaction. The
     previous version issued one connect + CREATE TABLE + UPDATE + COMMIT
     per n-gram, which is tens of thousands of fsyncs per document. Counters
     also collapse duplicates before they ever reach SQLite -- in real text
     the top POS bigrams repeat constantly, so a document with 40,000
     bigram occurrences typically writes only a few hundred rows.

  2. **Text is fed to spaCy as a stream of paragraph-aligned chunks via
     `nlp.pipe`,** instead of one giant string. spaCy's parser is
     superlinear in memory on very long docs, and `nlp.pipe` can batch and
     (optionally) multiprocess. Chunk boundaries are placed at paragraph
     breaks so no sentence is cut in half.
"""
from __future__ import annotations

import logging
import os
from collections import Counter
from typing import Iterator

from pattern_learner.grammar import store

logger = logging.getLogger("pattern_learner.grammar_extractor")

_nlp = None

# Only the components we actually read are enabled. `ner` and `lemmatizer`
# are pure overhead here -- we use `token.pos_`, `token.dep_`, `token.head`
# and `doc.sents`, which come from tok2vec/tagger/attribute_ruler/parser.
_DISABLED_PIPES = ["ner", "lemmatizer", "textcat"]

# spaCy's parser allocates roughly linearly in document length but with a
# large constant; ~40k characters per doc keeps peak memory modest while
# still giving nlp.pipe enough work per batch to amortise its overhead.
CHUNK_CHARS = 40_000


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy

        _nlp = spacy.load("en_core_web_sm", disable=_DISABLED_PIPES)
        # Chunking below keeps individual docs well under this, but raise the
        # ceiling so a single pathological paragraph can't raise E088.
        _nlp.max_length = max(_nlp.max_length, CHUNK_CHARS * 4)
    return _nlp


def _chunks(text: str, size: int = CHUNK_CHARS) -> Iterator[str]:
    """Split text into ~`size`-character pieces, breaking only at paragraph
    boundaries so sentences are never split across chunks."""
    if len(text) <= size:
        if text.strip():
            yield text
        return

    buf: list[str] = []
    buf_len = 0
    for para in text.split("\n\n"):
        para_len = len(para) + 2
        if buf and buf_len + para_len > size:
            yield "\n\n".join(buf)
            buf, buf_len = [], 0
        buf.append(para)
        buf_len += para_len
        # A single paragraph longer than the chunk size still has to go out
        # on its own rather than growing the buffer unboundedly.
        if buf_len >= size:
            yield "\n\n".join(buf)
            buf, buf_len = [], 0
    if buf:
        tail = "\n\n".join(buf)
        if tail.strip():
            yield tail


def _ngrams(tags: list[str], n: int) -> Iterator[str]:
    for i in range(len(tags) - n + 1):
        yield "|".join(tags[i : i + n])


def learn_from_text(text: str, source: str = "", max_chars: int = 200_000,
                     batch_size: int = 8, n_process: int = 1) -> dict:
    """Processes `text` and updates the grammar DB.

    Returns a small summary dict for logging. `max_chars` caps how much of a
    single document spaCy processes in one call, purely to keep the
    per-document processing time bounded on modest hardware -- the rest of a
    very large document is still captured for the training corpus, just not
    for grammar statistics.

    `n_process` > 1 fans the parse out across processes; it's off by default
    because for anything under a few hundred KB the fork/pickle overhead
    exceeds the win on a 2-core box. `PATTERN_LEARNER_SPACY_PROCESSES` can
    override it globally.
    """
    store.ensure_seeded()
    nlp = _get_nlp()
    n_process = int(os.environ.get("PATTERN_LEARNER_SPACY_PROCESSES", n_process))

    truncated = text[:max_chars]

    # Aggregate everything in memory first -- see module docstring.
    ngram_counts: Counter[tuple[int, str]] = Counter()
    dep_counts: Counter[tuple[str, str, str]] = Counter()
    template_counts: Counter[str] = Counter()
    vocab_counts: Counter[tuple[str, str]] = Counter()
    # First-seen example per key, matching the previous keep-first behaviour.
    dep_examples: dict[tuple[str, str, str], str] = {}
    template_examples: dict[str, str] = {}

    sentence_count = 0
    ngram_total = 0
    dep_total = 0

    docs = nlp.pipe(_chunks(truncated), batch_size=batch_size, n_process=n_process)
    for doc in docs:
        for sent in doc.sents:
            tokens = [t for t in sent if not t.is_space]
            if len(tokens) < 2:
                continue
            sentence_count += 1
            tags = [t.pos_ for t in tokens]

            for bigram in _ngrams(tags, 2):
                ngram_counts[(2, bigram)] += 1
                ngram_total += 1
            for trigram in _ngrams(tags, 3):
                ngram_counts[(3, trigram)] += 1
                ngram_total += 1

            # Coarse whole-sentence shape, capped in length so wildly long
            # sentences don't each become a unique one-off template.
            shape = "|".join(tags[:12])
            template_counts[shape] += 1
            template_examples.setdefault(shape, sent.text.strip()[:200])

            for token in tokens:
                head = token.head
                if head is not token:
                    key = (head.pos_, token.dep_, token.pos_)
                    dep_counts[key] += 1
                    dep_examples.setdefault(key, f"{head.text} -{token.dep_}-> {token.text}")
                    dep_total += 1

                if token.is_alpha:
                    vocab_counts[(token.text.lower(), token.pos_)] += 1

    # ...then write it all in one transaction.
    with store.connect() as conn:
        store.bulk_upsert_counts(
            "pos_ngrams",
            ((key, count, None) for key, count in ngram_counts.items()),
            conn=conn,
        )
        store.bulk_upsert_counts(
            "dependency_patterns",
            ((key, count, dep_examples.get(key)) for key, count in dep_counts.items()),
            conn=conn,
        )
        store.bulk_upsert_counts(
            "sentence_templates",
            (((key,), count, template_examples.get(key)) for key, count in template_counts.items()),
            conn=conn,
        )
        store.bulk_upsert_counts(
            "vocabulary_pos",
            ((key, count, None) for key, count in vocab_counts.items()),
            conn=conn,
        )
        store.bump_meta_counter("sentences_seen", by=sentence_count, conn=conn)

    logger.info(
        "grammar: learned from %s (%d sentences, %d ngrams -> %d rows, %d deps -> %d rows)",
        source or "<text>", sentence_count, ngram_total, len(ngram_counts),
        dep_total, len(dep_counts),
    )
    return {
        "sentences": sentence_count,
        "ngrams": ngram_total,
        "dependencies": dep_total,
        "unique_ngrams": len(ngram_counts),
        "unique_dependencies": len(dep_counts),
        "vocabulary": len(vocab_counts),
    }
