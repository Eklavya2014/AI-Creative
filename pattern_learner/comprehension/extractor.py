"""
Extracts structured facts from a document's dependency parse.

Five things are pulled out of every sentence:

  concepts      -- noun chunks, reduced to their head noun, filtered to
                   content-bearing words
  definitions   -- copula patterns ("photosynthesis IS a process"), which
                   give a concept's genus
  relations     -- subject-verb-object triples, the factual backbone
  attributes    -- adjectival modifiers, how a concept gets described
  co-occurrence -- concepts sharing a sentence, for related topics

Everything is lemmatized so that "converts", "converting", and "converted"
collapse into one fact rather than three, and counted so that repeated
statements across documents strengthen a fact instead of duplicating it.

Precision is preferred over recall throughout. A wrong extracted fact is
worse than a missing one, because the system states these facts as things
it knows. Pronoun subjects are dropped (an unresolved "it" is not a fact),
as are stopword-headed chunks and single-character tokens.
"""
from __future__ import annotations

import logging
from collections import Counter

from pattern_learner.comprehension import knowledge

logger = logging.getLogger("pattern_learner.comprehension")

_CHUNK_CHARS = 80_000

# Verbs that carry no factual content on their own; a relation built from
# them ("it has", "there is") states nothing useful.
_LIGHT_VERBS = {"be", "have", "do", "become", "seem", "appear", "get", "make", "take"}

# Copula-style verbs that introduce a definition rather than an action.
_COPULAS = {"be", "become", "constitute", "represent", "denote", "mean"}

_MIN_CONCEPT_LEN = 3


def _is_content_noun(token) -> bool:
    return (
        token.pos_ in ("NOUN", "PROPN")
        and not token.is_stop
        and token.is_alpha
        and len(token.text) >= _MIN_CONCEPT_LEN
    )


def _concept_of(token) -> str | None:
    """Normalized concept string for a nominal token."""
    if not _is_content_noun(token):
        return None
    lemma = token.lemma_.lower().strip()
    if len(lemma) < _MIN_CONCEPT_LEN or not lemma.isalpha():
        return None
    return lemma


def _chunk_text(text: str, size: int = _CHUNK_CHARS) -> list[str]:
    if len(text) <= size:
        return [text]
    chunks, current, current_len = [], [], 0
    for para in text.split("\n\n"):
        plen = len(para) + 2
        if current_len + plen > size and current:
            chunks.append("\n\n".join(current))
            current, current_len = [], 0
        if plen > size:
            for i in range(0, len(para), size):
                chunks.append(para[i : i + size])
            continue
        current.append(para)
        current_len += plen
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def learn_from_text(text: str, source: str = "", nlp=None, docs: list | None = None) -> dict:
    """Parse `text`, extract structured knowledge, and merge it into the
    knowledge base. Returns a summary of what was found.

    `docs`: pre-parsed spaCy Doc objects for this text's chunks (see
    `grammar.extractor.parse_document`). Passing these avoids re-parsing
    text the grammar extractor has already parsed with the same pipeline --
    previously each ingested document was parsed twice. When omitted, this
    function parses the text itself.
    """
    if docs is None:
        if nlp is None:
            # Shared with the grammar extractor so a document is parsed by
            # one pipeline instance rather than two loaded side by side.
            from pattern_learner.grammar.extractor import get_nlp
            nlp = get_nlp()
        docs = [nlp(chunk) for chunk in _chunk_text(text)]

    concept_counts: Counter[str] = Counter()
    doc_concepts: set[str] = set()
    definitions: Counter[tuple[str, str]] = Counter()
    relations: Counter[tuple[str, str, str]] = Counter()
    attributes: Counter[tuple[str, str]] = Counter()
    co_occurrence: Counter[tuple[str, str]] = Counter()

    for doc in docs:
        for sent in doc.sents:
            sentence_concepts: set[str] = set()

            for token in sent:
                concept = _concept_of(token)
                if concept:
                    concept_counts[concept] += 1
                    sentence_concepts.add(concept)

                # Attributes: adjectival modifier attached to a noun.
                if token.dep_ == "amod" and token.pos_ == "ADJ":
                    head_concept = _concept_of(token.head)
                    if head_concept and token.is_alpha and not token.is_stop:
                        attributes[(head_concept, token.lemma_.lower())] += 1

            # Definitions and relations hang off the verb.
            for token in sent:
                if token.pos_ not in ("VERB", "AUX"):
                    continue

                subjects = [c for c in token.children if c.dep_ == "nsubj"]
                if len(subjects) != 1:
                    continue
                subject = _concept_of(subjects[0])
                if subject is None:
                    continue

                verb_lemma = token.lemma_.lower()

                if verb_lemma in _COPULAS:
                    # "X is a Y" -- the attribute complement gives the genus.
                    for child in token.children:
                        if child.dep_ in ("attr", "acomp", "oprd"):
                            genus = _concept_of(child)
                            if genus and genus != subject:
                                definitions[(subject, genus)] += 1
                    continue

                if verb_lemma in _LIGHT_VERBS:
                    continue

                # "X verbs Y" -- direct object first.
                found: list[tuple[str, str]] = []
                for child in token.children:
                    if child.dep_ == "dobj":
                        obj = _concept_of(child)
                        if obj:
                            found.append((verb_lemma, obj))

                # Otherwise the object of an attached preposition. The
                # preposition has to stay in the predicate: dropping it
                # turns "occurs in stages" into the meaningless "occurs
                # stages", and "depends on water" into "depends water".
                if not found:
                    for child in token.children:
                        if child.dep_ != "prep":
                            continue
                        for grandchild in child.children:
                            if grandchild.dep_ != "pobj":
                                continue
                            obj = _concept_of(grandchild)
                            if obj:
                                found.append((f"{verb_lemma} {child.lower_}", obj))

                for predicate, obj in found:
                    if obj != subject:
                        relations[(subject, predicate, obj)] += 1

            # Co-occurrence, recorded in both directions so either concept
            # can be looked up.
            ordered = sorted(sentence_concepts)
            for i, a in enumerate(ordered):
                for b in ordered[i + 1 :]:
                    co_occurrence[(a, b)] += 1
                    co_occurrence[(b, a)] += 1

            doc_concepts |= sentence_concepts

    knowledge.bulk_merge(
        concepts=dict(concept_counts),
        doc_concepts=doc_concepts,
        definitions=dict(definitions),
        relations=dict(relations),
        attributes=dict(attributes),
        co_occurrence=dict(co_occurrence),
        source=source or None,
        documents=1,
    )

    summary = {
        "concepts": len(concept_counts),
        "definitions": len(definitions),
        "relations": len(relations),
        "attributes": len(attributes),
    }
    logger.info(
        "comprehension: %s -> %d concepts, %d definitions, %d relations, %d attributes",
        source or "<text>", summary["concepts"], summary["definitions"],
        summary["relations"], summary["attributes"],
    )
    return summary
