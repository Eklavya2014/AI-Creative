"""
The grammar checker: where the knowledge base stops being a passive record
and starts being used to judge sentences.

Two independent sources of judgement are combined:

  1. Rule-based checks driven by the curated knowledge in seed_rules.py.
     These are deterministic and each one names the `rule_id` that
     justifies it, so every finding can be traced to a stated rule and
     explained rather than merely asserted.
  2. Statistical plausibility from the learned corpus. A POS trigram the
     system has never seen in any ingested document is flagged as unusual.
     This is explicitly *weaker* evidence than a rule violation -- unseen
     is not the same as wrong, especially early on when little text has
     been read -- so it is reported at a lower severity and suppressed
     entirely until enough text has been ingested for absence to mean
     anything.

Design constraint that matters: a checker that cries wolf is worse than no
checker. Every rule-based check here is written to fire only on
constructions it can actually identify from the dependency parse, and
prefers a missed error over a false accusation. Where a check cannot be
made reliable (for example, comma splices across arbitrary conjunctive
adverbs) it is deliberately narrow.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from pattern_learner.grammar import store
from pattern_learner.grammar.seed_rules import (
    ALWAYS_SINGULAR_SUBJECTS,
    CONJUNCTIVE_ADVERBS,
    COORDINATING_CONJUNCTIONS,
    IRREGULAR_VERBS,
)

SEVERITY_ERROR = "error"        # violates a stated rule
SEVERITY_WARNING = "warning"    # probably wrong, but context could justify it
SEVERITY_INFO = "info"          # unusual per learned statistics, not necessarily wrong

# Statistical flagging stays off until the corpus is large enough that
# "never seen" carries information. Below this, absence just means the
# system has not read much yet.
MIN_SENTENCES_FOR_STATISTICAL_CHECKS = 500


@dataclass
class Finding:
    severity: str
    message: str
    rule_id: str | None
    span: str
    suggestion: str | None = None

    def __str__(self) -> str:
        base = f"[{self.severity}] {self.message}"
        if self.suggestion:
            base += f"  -> {self.suggestion}"
        if self.rule_id:
            base += f"  ({self.rule_id})"
        return base


@dataclass
class CheckResult:
    text: str
    findings: list[Finding]

    @property
    def is_clean(self) -> bool:
        return not any(f.severity == SEVERITY_ERROR for f in self.findings)

    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == SEVERITY_ERROR]


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

_VOWEL_SOUND_EXCEPTIONS_AN = {
    # Written with a consonant letter but pronounced with a vowel sound.
    "hour", "honest", "honour", "honor", "heir", "honestly", "hourly",
}
_VOWEL_SOUND_EXCEPTIONS_A = {
    # Written with a vowel letter but pronounced with a consonant sound.
    "university", "unicorn", "uniform", "unit", "union", "unique", "user",
    "european", "one", "once", "useful", "usual", "utility",
}
# Letters whose *names* begin with a vowel sound, for initialisms ("an MRI").
_VOWEL_SOUND_LETTERS = set("aefhilmnorsx")


def _starts_with_vowel_sound(word: str) -> bool:
    lower = word.lower().strip(".,;:!?\"'")
    if not lower:
        return False
    if lower in _VOWEL_SOUND_EXCEPTIONS_AN:
        return True
    if lower in _VOWEL_SOUND_EXCEPTIONS_A:
        return False
    # Initialism such as "MRI" or "FBI": pronounced letter by letter, so the
    # article depends on the first letter's name, not its spelling.
    if word.isupper() and len(word) > 1:
        return word[0].lower() in _VOWEL_SOUND_LETTERS
    return lower[0] in "aeiou"


def check_articles(doc) -> list[Finding]:
    findings = []
    for token in doc:
        if token.lower_ not in ("a", "an"):
            continue
        nxt = token.nbor(1) if token.i + 1 < len(doc) else None
        if nxt is None or not nxt.is_alpha:
            continue
        vowel_sound = _starts_with_vowel_sound(nxt.text)
        if token.lower_ == "a" and vowel_sound:
            findings.append(Finding(
                SEVERITY_ERROR,
                f"'a {nxt.text}' should use 'an' before a vowel sound",
                "articles.a_vs_an", f"a {nxt.text}", f"an {nxt.text}",
            ))
        elif token.lower_ == "an" and not vowel_sound:
            findings.append(Finding(
                SEVERITY_ERROR,
                f"'an {nxt.text}' should use 'a' before a consonant sound",
                "articles.a_vs_an", f"an {nxt.text}", f"a {nxt.text}",
            ))
    return findings


# Irregular present-tense pairs. Deriving these from the lemma produces
# nonsense for 'be' and 'have' ("dogs be", "dog haves"), so they are listed.
_SINGULAR_TO_PLURAL = {"is": "are", "was": "were", "has": "have", "does": "do"}
_PLURAL_TO_SINGULAR = {"are": "is", "were": "was", "have": "has", "do": "does"}


def _plural_form(verb) -> str:
    """The plural-agreeing form of a singular present-tense verb."""
    if verb.lower_ in _SINGULAR_TO_PLURAL:
        return _SINGULAR_TO_PLURAL[verb.lower_]
    return verb.lemma_


def _singular_form(verb) -> str:
    """The third-person-singular form of a plural present-tense verb."""
    if verb.lower_ in _PLURAL_TO_SINGULAR:
        return _PLURAL_TO_SINGULAR[verb.lower_]
    lemma = verb.lemma_
    if lemma.endswith(("s", "sh", "ch", "x", "z")):
        return lemma + "es"
    if lemma.endswith("y") and len(lemma) > 1 and lemma[-2] not in "aeiou":
        return lemma[:-1] + "ies"
    return lemma + "s"


def _is_partitive_with_plural(token) -> bool:
    """True for partitive subjects that legitimately take a plural verb.

    Constructions like "one in five of all bird species are found" and "a
    number of factors were involved" follow notional agreement: the verb
    matches the quantity being described rather than the grammatically
    singular head word. Treating these as errors is over-prescriptive and
    was the single false positive across 150 real edited sentences.
    """
    for child in token.children:
        if child.dep_ != "prep" or child.lower_ not in ("in", "of"):
            continue
        for grandchild in child.children:
            if grandchild.dep_ == "pobj" and grandchild.tag_ in ("NNS", "NNPS"):
                return True
            # "one in five of all species": the plural noun can sit one
            # prepositional phrase further out.
            for great in grandchild.children:
                if great.dep_ == "prep":
                    for g2 in great.children:
                        if g2.dep_ == "pobj" and g2.tag_ in ("NNS", "NNPS"):
                            return True
    return False


def _is_singular(token) -> bool | None:
    """Number of a nominal, or None when it cannot be determined confidently."""
    if _is_partitive_with_plural(token):
        return None    # notional agreement applies; do not judge
    if token.lower_ in ALWAYS_SINGULAR_SUBJECTS:
        return True
    if token.lower_ in ("he", "she", "it"):
        return True
    if token.tag_ in ("NNS", "NNPS"):
        return False
    if token.tag_ in ("NN", "NNP"):
        return True
    return None


def check_subject_verb_agreement(doc) -> list[Finding]:
    """Flag present-tense agreement mismatches found via the dependency parse.

    Only third-person present-tense cases are checked, because those are
    the ones where English actually marks number on the verb and where the
    parse gives enough information to be confident.
    """
    findings = []
    for token in doc:
        if token.pos_ not in ("VERB", "AUX"):
            continue

        # Only present tense marks number in English.
        if token.tag_ not in ("VBZ", "VBP"):
            continue

        # In perfect and progressive tenses the tensed auxiliary carries the
        # number ("Scientists HAS studied"), but spaCy attaches the subject
        # to the participle and leaves the auxiliary as its `aux` child. So
        # when this token is an auxiliary, look for the subject on its head.
        subject_owner = token.head if token.dep_ == "aux" else token
        subjects = [c for c in subject_owner.children if c.dep_ in ("nsubj", "nsubjpass")]
        if len(subjects) != 1:
            continue  # unclear subject: stay quiet rather than guess
        subject = subjects[0]
        # First/second person pronouns never take the -s form.
        if subject.lower_ in ("i", "you", "we", "they"):
            continue

        # Coordinated subjects follow their own rules, and spaCy attaches
        # the whole coordination to the first conjunct -- so naively reading
        # the number off `subject` gets "Neither the dogs nor the cat is
        # hungry" wrong. Resolve the coordination explicitly instead.
        conjuncts = [c for c in subject.children if c.dep_ == "conj"]
        if conjuncts:
            coordinators = {c.lower_ for c in subject.children if c.dep_ == "cc"}
            if "and" in coordinators:
                # agreement.compound_and: 'and' makes the subject plural.
                subject_singular = False
            elif coordinators & {"or", "nor"}:
                # agreement.compound_or: the verb agrees with the nearest
                # subject, which is the final conjunct.
                nearest = max(conjuncts, key=lambda c: c.i)
                subject_singular = _is_singular(nearest)
            else:
                continue
        else:
            subject_singular = _is_singular(subject)

        if subject_singular is None:
            continue

        # An "of"-phrase between subject and verb does not change the
        # subject's number, which is exactly the trap in
        # agreement.intervening_phrase, so no special-casing is needed here.
        verb_singular = token.tag_ == "VBZ"

        if subject_singular and not verb_singular:
            findings.append(Finding(
                SEVERITY_ERROR,
                f"singular subject '{subject.text}' does not agree with plural verb '{token.text}'",
                "agreement.subject_verb.basic",
                f"{subject.text} {token.text}",
                f"{subject.text} {_singular_form(token)}",
            ))
        elif not subject_singular and verb_singular:
            findings.append(Finding(
                SEVERITY_ERROR,
                f"plural subject '{subject.text}' does not agree with singular verb '{token.text}'",
                "agreement.subject_verb.basic",
                f"{subject.text} {token.text}",
                f"{subject.text} {_plural_form(token)}",
            ))
    return findings


def check_irregular_participles(doc) -> list[Finding]:
    """Catch 'has went' / 'have came': a perfect auxiliary followed by a
    simple-past form where the past participle differs."""
    findings = []
    past_to_base = {}
    for base, (past, participle) in IRREGULAR_VERBS.items():
        if past != participle:
            for form in past.split("/"):
                past_to_base[form] = (base, participle)

    for token in doc:
        if token.lower_ not in ("has", "have", "had"):
            continue
        nxt = token.nbor(1) if token.i + 1 < len(doc) else None
        if nxt is None:
            continue
        entry = past_to_base.get(nxt.lower_)
        if entry:
            base, participle = entry
            findings.append(Finding(
                SEVERITY_ERROR,
                f"'{token.text} {nxt.text}' uses a past-tense form after a perfect auxiliary",
                "verbs.irregular",
                f"{token.text} {nxt.text}",
                f"{token.text} {participle}",
            ))
    return findings


def check_confusables(doc) -> list[Finding]:
    """Word-confusion checks that can be made confidently from local context."""
    findings = []
    text = doc.text

    for match in re.finditer(r"\b(could|should|would|must|might)\s+of\b", text, re.IGNORECASE):
        modal = match.group(1)
        findings.append(Finding(
            SEVERITY_ERROR,
            f"'{match.group(0)}' is never correct; 'of' is not a verb",
            "confusions.have_of", match.group(0), f"{modal} have",
        ))

    for token in doc:
        # "its" used where a verb follows strongly suggests "it's".
        if token.lower_ == "its" and token.i + 1 < len(doc):
            nxt = token.nbor(1)
            if nxt.pos_ in ("VERB", "AUX") and nxt.tag_ in ("VBZ", "VBG", "VBN"):
                findings.append(Finding(
                    SEVERITY_WARNING,
                    f"'its {nxt.text}' may need the contraction \"it's\" (it is/it has)",
                    "confusions.its_its", f"its {nxt.text}", f"it's {nxt.text}",
                ))
        # "your" followed by a participle/adjective often should be "you're".
        if token.lower_ == "your" and token.i + 1 < len(doc):
            nxt = token.nbor(1)
            if nxt.tag_ == "VBG":
                findings.append(Finding(
                    SEVERITY_WARNING,
                    f"'your {nxt.text}' may need the contraction \"you're\" (you are)",
                    "confusions.your_youre", f"your {nxt.text}", f"you're {nxt.text}",
                ))
        # Comparative + "then" is nearly always a "than" error.
        if token.lower_ == "then" and token.i > 0:
            prev = token.nbor(-1)
            if prev.tag_ in ("JJR", "RBR") or prev.lower_ in ("more", "less", "fewer", "rather"):
                findings.append(Finding(
                    SEVERITY_ERROR,
                    f"comparison after '{prev.text}' requires 'than', not 'then'",
                    "confusions.then_than", f"{prev.text} then", f"{prev.text} than",
                ))
    return findings


def check_double_comparative(doc) -> list[Finding]:
    findings = []
    for token in doc:
        if token.lower_ in ("more", "most") and token.i + 1 < len(doc):
            nxt = token.nbor(1)
            if nxt.tag_ in ("JJR", "JJS", "RBR", "RBS"):
                correct = nxt.text if token.lower_ == "more" else nxt.text
                findings.append(Finding(
                    SEVERITY_ERROR,
                    f"'{token.text} {nxt.text}' doubles the comparison",
                    "comparison.comparative",
                    f"{token.text} {nxt.text}", correct,
                ))
    return findings


def check_indefinite_pronoun_agreement(doc) -> list[Finding]:
    findings = []
    for token in doc:
        if token.lower_ not in ALWAYS_SINGULAR_SUBJECTS:
            continue
        # Only when this word is itself the subject of the verb.
        if token.dep_ not in ("nsubj", "nsubjpass"):
            continue
        # "One in five of all species are found here" takes a plural verb by
        # notional agreement, so it is not an error.
        if _is_partitive_with_plural(token):
            continue
        head = token.head
        if head.pos_ not in ("VERB", "AUX"):
            continue
        if head.lower_ in ("are", "were") or head.tag_ == "VBP":
            suggestion = {"are": "is", "were": "was"}.get(head.lower_)
            findings.append(Finding(
                SEVERITY_ERROR,
                f"'{token.text}' is singular and needs a singular verb, not '{head.text}'",
                "agreement.indefinite_pronouns",
                f"{token.text} {head.text}",
                f"{token.text} {suggestion}" if suggestion else None,
            ))
    return findings


def _seen_as_verb(word: str) -> bool:
    """Has this word ever been observed acting as a verb in ingested text?

    Used to second-guess a single mis-tagged parse. This is one of the
    places where reading more documents makes the checker measurably
    better, rather than just making the corpus larger.
    """
    with store.connect() as conn:
        row = conn.execute(
            "SELECT count FROM vocabulary_pos WHERE word = ? AND pos IN ('VERB', 'AUX')",
            (word.lower(),),
        ).fetchone()
    return row is not None and row[0] > 0


def check_sentence_completeness(doc) -> list[Finding]:
    """Flag sentences with no finite verb, and dependent clauses standing alone."""
    findings = []
    for sent in doc.sents:
        tokens = [t for t in sent if not t.is_space and not t.is_punct]
        if len(tokens) < 3:
            continue  # too short to judge; could be a legitimate fragment

        has_finite_verb = any(
            t.pos_ in ("VERB", "AUX") and t.tag_ in ("VBZ", "VBP", "VBD", "MD")
            for t in sent
        )
        root = sent.root
        if not has_finite_verb:
            # Guard against tagger error before accusing the writer. The
            # small spaCy model mis-tags the main verb of short, contextless
            # sentences as a noun ("The dogs bark loudly" parses with
            # bark/NOUN as root), which would otherwise produce a confident
            # false accusation. If the root was never tagged as a verb here
            # but HAS been observed as a verb somewhere in the ingested
            # corpus, trust the corpus over this one parse and stay quiet.
            if root.pos_ not in ("VERB", "AUX") and _seen_as_verb(root.text):
                continue
            findings.append(Finding(
                SEVERITY_WARNING,
                "sentence has no finite verb, so it may be a fragment",
                "sentence.fragment", sent.text.strip()[:80],
            ))
            continue

        # A sentence opening with a subordinator and containing only one
        # clause is a classic dependent-clause fragment.
        first = tokens[0]
        if first.pos_ == "SCONJ" and first.dep_ == "mark":
            # Compare heads by index: spaCy Token objects are transient
            # proxies, so `t.head is root` is never True.
            other_clauses = [
                t for t in sent
                if t.dep_ in ("advcl", "ccomp", "conj") and t.head.i == root.i
            ]
            if not other_clauses:
                findings.append(Finding(
                    SEVERITY_WARNING,
                    f"sentence starts with '{first.text}' but has no independent clause",
                    "sentence.dependent_clause", sent.text.strip()[:80],
                ))
    return findings


def check_capitalization(doc) -> list[Finding]:
    findings = []
    for sent in doc.sents:
        tokens = [t for t in sent if not t.is_space]
        if not tokens:
            continue
        first = tokens[0]
        if first.is_alpha and first.text[0].islower():
            findings.append(Finding(
                SEVERITY_ERROR,
                f"sentence starts with lowercase '{first.text}'",
                "punctuation.capitalization", first.text,
                first.text.capitalize(),
            ))
    for token in doc:
        if token.lower_ == "i" and token.pos_ == "PRON" and token.text == "i":
            findings.append(Finding(
                SEVERITY_ERROR,
                "the pronoun 'I' is always capitalized",
                "punctuation.capitalization", "i", "I",
            ))
    return findings


def check_comma_splice(doc) -> list[Finding]:
    """Narrow comma-splice detection.

    Only fires on the unambiguous pattern: a comma directly followed by a
    conjunctive adverb ('however', 'therefore') that introduces a second
    independent clause. General comma-splice detection needs reliable
    clause-boundary identification, which the parse does not give with
    enough confidence to avoid false positives.
    """
    findings = []
    for token in doc:
        if token.text != "," or token.i + 1 >= len(doc):
            continue
        nxt = token.nbor(1)
        if nxt.lower_ not in CONJUNCTIVE_ADVERBS:
            continue
        after = [t for t in doc[nxt.i + 1 :] if not t.is_punct and not t.is_space]
        if any(t.pos_ in ("VERB", "AUX") for t in after[:6]):
            findings.append(Finding(
                SEVERITY_ERROR,
                f"'{nxt.text}' is an adverb, not a conjunction, so a comma cannot join the clauses",
                "discourse.transitions",
                f", {nxt.text}", f"; {nxt.text},",
            ))
    return findings


def check_repeated_words(doc) -> list[Finding]:
    findings = []
    for token in doc:
        if token.i + 1 >= len(doc) or not token.is_alpha:
            continue
        nxt = token.nbor(1)
        if token.lower_ == nxt.lower_ and token.lower_ not in ("had", "that"):
            findings.append(Finding(
                SEVERITY_ERROR,
                f"the word '{token.text}' is repeated",
                None, f"{token.text} {nxt.text}", token.text,
            ))
    return findings


def check_statistical_plausibility(doc, min_sentences: int = MIN_SENTENCES_FOR_STATISTICAL_CHECKS
                                    ) -> list[Finding]:
    """Flag POS trigrams never observed in any ingested document.

    Reported at info severity only: an unseen construction is unusual
    relative to what has been read, which is a much weaker claim than
    ungrammatical.
    """
    stats = store.stats()
    if stats["sentences_seen"] < min_sentences:
        return []

    findings = []
    for sent in doc.sents:
        tags = [t.pos_ for t in sent if not t.is_space]
        for i in range(len(tags) - 2):
            trigram = tags[i : i + 3]
            if store.ngram_is_attested(trigram) == 0:
                span_tokens = [t.text for t in sent if not t.is_space][i : i + 3]
                findings.append(Finding(
                    SEVERITY_INFO,
                    f"POS sequence {'|'.join(trigram)} has not been seen in any ingested text",
                    None, " ".join(span_tokens),
                ))
    return findings


ALL_CHECKS = (
    check_articles,
    check_subject_verb_agreement,
    check_irregular_participles,
    check_confusables,
    check_double_comparative,
    check_indefinite_pronoun_agreement,
    check_sentence_completeness,
    check_capitalization,
    check_comma_splice,
    check_repeated_words,
)


def check_text(text: str, include_statistical: bool = False) -> CheckResult:
    """Run every check over `text` and return the combined findings.

    Statistical plausibility is opt-in because it is advisory rather than
    corrective, and noisy on short inputs.
    """
    from pattern_learner.grammar.extractor import get_nlp

    store.ensure_seeded()
    doc = get_nlp()(text)

    findings: list[Finding] = []
    for check in ALL_CHECKS:
        findings.extend(check(doc))
    if include_statistical:
        findings.extend(check_statistical_plausibility(doc))

    severity_order = {SEVERITY_ERROR: 0, SEVERITY_WARNING: 1, SEVERITY_INFO: 2}
    findings.sort(key=lambda f: severity_order.get(f.severity, 3))
    return CheckResult(text=text, findings=findings)


def explain(rule_id: str) -> str:
    """Render a curated rule as human-readable text, including its
    counter-examples and exceptions -- the parts that actually make a rule
    usable rather than merely stated."""
    rule = store.get_rule(rule_id)
    if rule is None:
        return f"No rule with id {rule_id!r}."

    lines = [
        f"{rule['name']}  [{rule['category']}, tier {rule['tier']}]",
        f"  {rule['explanation']}",
    ]
    if rule["correct"]:
        lines.append("  Correct:")
        lines.extend(f"    + {ex}" for ex in rule["correct"])
    if rule["incorrect"]:
        lines.append("  Incorrect:")
        lines.extend(f"    - {ex}" for ex in rule["incorrect"])
    if rule["exceptions"]:
        lines.append("  Exceptions:")
        lines.extend(f"    ! {ex}" for ex in rule["exceptions"])
    if rule["related"]:
        lines.append(f"  Related: {', '.join(rule['related'])}")
    return "\n".join(lines)
