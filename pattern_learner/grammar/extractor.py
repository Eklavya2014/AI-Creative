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
"""
from __future__ import annotations

import logging

from pattern_learner.grammar import store

logger = logging.getLogger("pattern_learner.grammar_extractor")

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    return _nlp


def _ngrams(tags: list[str], n: int) -> list[str]:
    return ["|".join(tags[i : i + n]) for i in range(len(tags) - n + 1)]


def learn_from_text(text: str, source: str = "", max_chars: int = 200_000) -> dict:
    """Processes `text` sentence by sentence and updates the grammar DB.
    Returns a small summary dict for logging. `max_chars` caps how much of
    a single document spaCy processes in one call, purely to keep the
    per-document processing time bounded on modest hardware -- the rest of
    a very large document is still captured for the training corpus, just
    not for grammar statistics."""
    store.ensure_seeded()
    nlp = _get_nlp()

    truncated = text[:max_chars]
    sentence_count = 0
    ngram_count = 0
    dep_count = 0

    for doc in nlp.pipe([truncated], batch_size=1):
        for sent in doc.sents:
            tokens = [t for t in sent if not t.is_space]
            if len(tokens) < 2:
                continue
            sentence_count += 1
            tags = [t.pos_ for t in tokens]

            for bigram in _ngrams(tags, 2):
                store.upsert_count("pos_ngrams", {"n": 2, "ngram": bigram})
                ngram_count += 1
            for trigram in _ngrams(tags, 3):
                store.upsert_count("pos_ngrams", {"n": 3, "ngram": trigram})
                ngram_count += 1

            # Coarse whole-sentence shape, capped in length so wildly long
            # sentences don't each become a unique one-off template.
            shape = "|".join(tags[:12])
            store.upsert_count("sentence_templates", {"pattern": shape}, example=sent.text.strip()[:200])

            for token in tokens:
                if token.head is not token:
                    store.upsert_count(
                        "dependency_patterns",
                        {
                            "head_pos": token.head.pos_,
                            "relation": token.dep_,
                            "child_pos": token.pos_,
                        },
                        example=f"{token.head.text} -{token.dep_}-> {token.text}",
                    )
                    dep_count += 1

                if token.is_alpha:
                    store.bump_vocabulary(token.text.lower(), token.pos_)

    store.bump_meta_counter("sentences_seen", by=sentence_count)
    logger.info("grammar: learned from %s (%d sentences, %d ngrams, %d deps)",
                source or "<text>", sentence_count, ngram_count, dep_count)
    return {"sentences": sentence_count, "ngrams": ngram_count, "dependencies": dep_count}
