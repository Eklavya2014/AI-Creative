"""
Composes a statement of what the system has recorded about a concept.

The sentences here are built from atomic facts pulled out of the knowledge
base and realized through templates. That is the entire point: the output
is assembled from isolated (subject, predicate, object) triples, genus
terms, and modifiers, so it is not a passage retrieved from any source
document. Running the result through pattern_learner.novelty shows a much
lower verbatim copy rate than the neural model's output, because these word
sequences were constructed rather than reproduced.

What this genuinely is: the system reporting, in its own sentence
structures, the facts it isolated across every document that mentioned the
concept -- including how often each was seen, which is information no
single source sentence contains.

What it is not: understanding in the human sense. There is no reasoning
here, no model of meaning, no ability to infer anything not stated in the
sources. Facts extracted from a bad parse will be stated just as
confidently as good ones, which is why counts are shown -- a fact seen once
is far weaker than one seen forty times.
"""
from __future__ import annotations

from pattern_learner.comprehension import knowledge


_IRREGULAR_THIRD_PERSON = {"be": "is", "have": "has", "do": "does", "go": "goes"}


def _plural_verb(predicate: str) -> str:
    """Third-person singular form of a predicate, for template realization.

    Predicates can be multi-word when the fact came from a prepositional
    object ("occur in", "mate with"). Only the verb takes the inflection --
    naively suffixing the whole string produced "occur ins stage" and
    "mate withs drone".
    """
    parts = predicate.split()
    if not parts:
        return predicate
    verb, rest = parts[0], parts[1:]

    if verb in _IRREGULAR_THIRD_PERSON:
        inflected = _IRREGULAR_THIRD_PERSON[verb]
    elif verb.endswith(("s", "sh", "ch", "x", "z")):
        inflected = verb + "es"
    elif verb.endswith("y") and len(verb) > 1 and verb[-2] not in "aeiou":
        inflected = verb[:-1] + "ies"
    else:
        inflected = verb + "s"

    return " ".join([inflected] + rest)


def _join(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def explain_concept(concept: str, min_count: int = 1, show_counts: bool = True) -> str:
    """Build a description of `concept` from stored facts."""
    concept = concept.lower().strip()

    if not knowledge.knows_about(concept):
        suggestions = knowledge.search_concepts(concept, limit=5)
        if suggestions:
            names = _join([s[0] for s in suggestions])
            return (f"I have not recorded anything about {concept!r}. "
                    f"Related concepts I do know: {names}.")
        return f"I have not recorded anything about {concept!r}."

    lines: list[str] = []

    definitions = [d for d in knowledge.get_definitions(concept) if d[1] >= min_count]
    relations = [r for r in knowledge.get_relations_as_subject(concept) if r[2] >= min_count]
    passive = [r for r in knowledge.get_relations_as_object(concept) if r[2] >= min_count]
    attributes = [a for a in knowledge.get_attributes(concept) if a[1] >= min_count]
    related = [r for r in knowledge.get_related(concept) if r[1] >= min_count]

    # What kind of thing it is.
    if definitions:
        genus_terms = [g for g, _, _ in definitions[:2]]
        lines.append(f"{concept.capitalize()} is a kind of {_join(genus_terms)}.")
    else:
        lines.append(f"{concept.capitalize()} is a concept I have seen described in the documents.")

    # What it does.
    if relations:
        clauses = []
        for predicate, obj, count in relations[:4]:
            clause = f"{_plural_verb(predicate)} {obj}"
            if show_counts:
                clause += f" [{count}x]"
            clauses.append(clause)
        lines.append(f"It {_join(clauses)}.")

    # What is done to it.
    if passive:
        clauses = []
        for subject, predicate, count in passive[:3]:
            clause = f"{subject} {_plural_verb(predicate)} it"
            if show_counts:
                clause += f" [{count}x]"
            clauses.append(clause)
        lines.append(f"According to the documents, {_join(clauses)}.")

    # How it is described.
    if attributes:
        adjectives = [a for a, _ in attributes[:5]]
        lines.append(f"It is most often described as {_join(adjectives)}.")

    # What it appears with.
    if related:
        names = _join([r for r, _ in related[:6]])
        lines.append(f"It is most often discussed alongside {names}.")

    # Provenance, so the reader can weigh confidence.
    with knowledge.connect() as conn:
        row = conn.execute(
            "SELECT mention_count, doc_count FROM concepts WHERE concept = ?", (concept,)
        ).fetchone()
    if row:
        mentions, docs = row
        lines.append(
            f"(Recorded from {mentions} mention(s) across {docs} document(s).)"
        )

    return "\n".join(lines)


def summarize_knowledge(limit: int = 15) -> str:
    """A high-level view of what the system has learned overall."""
    s = knowledge.stats()
    lines = [
        f"Knowledge extracted from {s['documents']} document(s):",
        f"  {s['concepts']:,} concepts",
        f"  {s['definitions']:,} definition facts (X is a Y)",
        f"  {s['relations']:,} relational facts (X does Y)",
        f"  {s['attributes']:,} descriptive facts (X is ADJ)",
        "",
        "Most frequently discussed concepts:",
    ]
    for concept, mentions, docs in knowledge.top_concepts(limit):
        lines.append(f"  {concept:24} {mentions:6,} mentions across {docs} doc(s)")
    return "\n".join(lines)
