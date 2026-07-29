"""
Tests for the grammar checker.

Both directions matter equally here. A checker that misses errors is
useless, but a checker that flags correct sentences is worse than useless,
because it trains the user to ignore it. The `test_no_false_positives_on_*`
cases are therefore as important as the detection cases.
"""
import pytest

from pattern_learner import config
from pattern_learner.grammar import store
from pattern_learner.grammar.checker import (
    SEVERITY_ERROR, SEVERITY_INFO, check_text, explain,
)


@pytest.fixture()
def isolated_grammar_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "GRAMMAR_DB", tmp_path / "checker_test.sqlite3")
    store.ensure_seeded()
    return config.GRAMMAR_DB


def _problems(text: str) -> list:
    return [f for f in check_text(text).findings if f.severity in ("error", "warning")]


# --- Detection --------------------------------------------------------------

@pytest.mark.parametrize("text,expected_rule", [
    ("The dogs barks loudly.", "agreement.subject_verb.basic"),
    ("The students writes essays.", "agreement.subject_verb.basic"),
    ("Everyone are ready.", "agreement.indefinite_pronouns"),
    ("She have went home.", "verbs.irregular"),
    ("I could of helped.", "confusions.have_of"),
    ("This is a hour long movie.", "articles.a_vs_an"),
    ("She has an university degree.", "articles.a_vs_an"),
    ("He is more faster.", "comparison.comparative"),
    ("He is taller then me.", "confusions.then_than"),
    ("the cat sat on the mat.", "punctuation.capitalization"),
    ("It was late, however we continued.", "discourse.transitions"),
])
def test_detects_error_with_correct_rule(isolated_grammar_db, text, expected_rule):
    findings = _problems(text)
    assert findings, f"expected an error for {text!r}"
    assert any(f.rule_id == expected_rule for f in findings), (
        f"expected rule {expected_rule} for {text!r}, got "
        f"{[f.rule_id for f in findings]}"
    )


def test_correlative_or_subject_uses_proximity_rule(isolated_grammar_db):
    """With 'or'/'nor' the verb agrees with the nearest subject, not the
    first one. spaCy hangs the whole coordination off the first conjunct,
    so reading number straight off the nsubj wrongly flagged the correct
    'Neither the dogs nor the cat is hungry.'"""
    assert _problems("Neither the dogs nor the cat is hungry.") == []
    assert _problems("Neither the cat nor the dogs are hungry.") == []
    # ...but a genuine violation of the proximity rule is still caught.
    findings = _problems("Neither the cat nor the dogs is hungry.")
    assert any(f.rule_id == "agreement.subject_verb.basic" for f in findings)


@pytest.mark.parametrize("text", [
    "Scientists has studied climate change for decades.",
    "The dogs is running fast.",
    "She have finished the work.",
])
def test_agreement_on_tensed_auxiliary(isolated_grammar_db, text):
    """In perfect and progressive tenses the auxiliary carries the number,
    but spaCy attaches the subject to the participle and leaves the
    auxiliary as an `aux` child -- so looking for the subject only on the
    tensed token itself missed every one of these."""
    findings = _problems(text)
    assert any(f.rule_id == "agreement.subject_verb.basic" for f in findings), (
        f"missed auxiliary agreement error in {text!r}"
    )


@pytest.mark.parametrize("text", [
    "Scientists have studied climate change for decades.",
    "She has finished the work.",
    "I have finished the work.",
    "You have finished the work.",
    "They have been studying for hours.",
])
def test_no_false_positives_on_correct_auxiliaries(isolated_grammar_db, text):
    assert _problems(text) == []


@pytest.mark.parametrize("text", [
    "One in five of all bird species are found in the Amazon rainforest.",
    "A number of factors were involved in the decision.",
])
def test_partitive_subjects_allow_notional_agreement(isolated_grammar_db, text):
    """Partitives take a plural verb by notional agreement -- the verb
    matches the quantity described, not the singular head word. This was
    the only false positive across 150 real edited sentences."""
    assert _problems(text) == []


def test_partitive_guard_does_not_mask_real_errors(isolated_grammar_db):
    assert _problems("Everyone are ready.")
    assert _problems("The dogs is hungry.")


def test_agreement_suggestions_are_real_word_forms(isolated_grammar_db):
    """Deriving the corrected verb from the lemma yields nonsense for 'be'
    and 'have' -- suggesting 'dogs be' instead of 'dogs are'."""
    findings = _problems("The dogs is hungry.")
    suggestions = [f.suggestion for f in findings if f.suggestion]
    assert any("dogs are" in s for s in suggestions)
    assert not any("dogs be" in s for s in suggestions)


def test_detects_repeated_word(isolated_grammar_db):
    findings = _problems("I saw the the bird.")
    assert any("repeated" in f.message for f in findings)


def test_detects_fragment(isolated_grammar_db):
    findings = _problems("Running through the park.")
    assert any(f.rule_id == "sentence.fragment" for f in findings)


def test_findings_carry_a_suggestion(isolated_grammar_db):
    findings = _problems("I could of helped.")
    assert any(f.suggestion and "could have" in f.suggestion for f in findings)


# --- False-positive resistance ---------------------------------------------

CORRECT_SENTENCES = [
    "She has gone to the store.",
    "I could have helped you.",
    "This is an hour-long movie.",
    "He is faster than me.",
    "Everyone is ready to go.",
    "The cat sat on the mat.",
    "It was late; however, we continued.",
    "She earned a university degree.",
    "Photosynthesis converts light energy into chemical energy.",
    "Although it was raining, we went outside.",
    "The box of old books is heavy.",
    "Water evaporates from the ocean surface and condenses into clouds.",
    "Scientists have studied this phenomenon for decades.",
    "Neither the dogs nor the cat is hungry.",
    "The committee has decided to postpone the vote.",
]


@pytest.mark.parametrize("text", CORRECT_SENTENCES)
def test_no_false_positives_on_correct_sentences(isolated_grammar_db, text):
    assert _problems(text) == [], f"false positive on correct sentence: {text!r}"


def test_subordinate_clause_with_main_clause_is_not_a_fragment(isolated_grammar_db):
    """Regression: comparing spaCy tokens with `is` instead of by index made
    this correct complex sentence look like a standalone dependent clause."""
    findings = _problems("Although it was raining, we went outside.")
    assert not any(f.rule_id == "sentence.dependent_clause" for f in findings)


def test_mis_tagged_verb_is_not_reported_once_seen_in_corpus(isolated_grammar_db):
    """The small spaCy model tags 'bark' as a noun in 'The dogs bark
    loudly', which would produce a confident false 'fragment' accusation.
    Once the word has been observed as a verb in ingested text, the checker
    trusts the corpus over the single parse."""
    assert _problems("The dogs bark loudly.")          # mis-tagged, nothing learned yet
    store.bulk_merge_counts(vocabulary={("bark", "VERB"): 5})
    assert _problems("The dogs bark loudly.") == []    # corpus now overrides the bad parse


# --- Statistical layer ------------------------------------------------------

def test_statistical_checks_stay_silent_until_enough_text_is_read(isolated_grammar_db):
    """'Never seen' means nothing when almost nothing has been read, so the
    statistical layer must not fire on a nearly empty corpus."""
    result = check_text("The quantum badger elucidates recursion.", include_statistical=True)
    assert [f for f in result.findings if f.severity == SEVERITY_INFO] == []


def test_statistical_findings_are_advisory_only(isolated_grammar_db):
    store.bulk_merge_counts(sentences_seen=10_000)
    result = check_text("Colorless green ideas sleep furiously.", include_statistical=True)
    stat_findings = [f for f in result.findings if f.severity == SEVERITY_INFO]
    assert all(f.severity != SEVERITY_ERROR for f in stat_findings)


# --- Explanations -----------------------------------------------------------

def test_explain_includes_examples_and_exceptions(isolated_grammar_db):
    text = explain("agreement.compound_and")
    assert "Compound subjects" in text
    assert "+" in text and "-" in text        # correct and incorrect examples
    assert "Exceptions:" in text              # this rule has a stated exception


def test_explain_unknown_rule_is_graceful(isolated_grammar_db):
    assert "No rule" in explain("does.not.exist")


def test_clean_sentence_reports_no_errors(isolated_grammar_db):
    result = check_text("The scientist recorded the results carefully.")
    assert result.is_clean
    assert result.errors() == []
