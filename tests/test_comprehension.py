"""
Tests for the comprehension layer -- fact extraction and statement
composition.

The central claim being tested is that composed statements are built from
extracted facts rather than lifted from source text. That is verified
directly by running the output through the copy-rate metric, not asserted.
"""
import pytest

from pattern_learner import config
from pattern_learner.comprehension import extractor, knowledge, explain
from pattern_learner.novelty import CorpusIndex, measure_novelty

SAMPLE = (
    "Photosynthesis is a biological process. Plants use photosynthesis to convert "
    "sunlight into chemical energy. The process releases oxygen into the atmosphere. "
    "Chloroplasts contain the green pigment chlorophyll. Photosynthesis occurs in "
    "the chloroplasts of plant cells. Green plants depend on sunlight. "
    "Photosynthesis requires water and carbon dioxide."
)


@pytest.fixture()
def isolated_knowledge_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path)
    return tmp_path / "knowledge_db" / "knowledge.sqlite3"


def test_extraction_finds_concepts_and_facts(isolated_knowledge_db):
    summary = extractor.learn_from_text(SAMPLE, source="sample.txt")
    assert summary["concepts"] > 5
    assert summary["relations"] > 0

    s = knowledge.stats()
    assert s["documents"] == 1
    assert s["concepts"] > 5


def test_definition_is_extracted_from_copula(isolated_knowledge_db):
    extractor.learn_from_text(SAMPLE, source="sample.txt")
    genera = [g for g, _, _ in knowledge.get_definitions("photosynthesis")]
    assert "process" in genera


def test_relation_is_extracted_with_direct_object(isolated_knowledge_db):
    extractor.learn_from_text(SAMPLE, source="sample.txt")
    facts = knowledge.get_relations_as_subject("photosynthesis")
    predicates = {p for p, _, _ in facts}
    # "Photosynthesis releases oxygen" / "requires water" should be captured.
    assert predicates, "no relations extracted for photosynthesis"
    assert any(p in ("release", "require", "occur in") for p in predicates)


def test_preposition_is_kept_in_the_predicate(isolated_knowledge_db):
    """Dropping the preposition turns "occurs in stages" into the
    meaningless "occurs stages", so prepositional facts must retain it."""
    extractor.learn_from_text(SAMPLE, source="sample.txt")
    facts = knowledge.get_relations_as_subject("photosynthesis")
    multiword = [p for p, _, _ in facts if " " in p]
    assert multiword, "expected at least one predicate carrying its preposition"
    assert all(not p.endswith(" ") for p in multiword)


def test_attributes_are_extracted(isolated_knowledge_db):
    extractor.learn_from_text(SAMPLE, source="sample.txt")
    adjectives = [a for a, _ in knowledge.get_attributes("plant")]
    assert "green" in adjectives


def test_counts_accumulate_across_documents(isolated_knowledge_db):
    extractor.learn_from_text(SAMPLE, source="a.txt")
    extractor.learn_from_text(SAMPLE, source="b.txt")
    assert knowledge.stats()["documents"] == 2
    with knowledge.connect() as conn:
        row = conn.execute(
            "SELECT doc_count FROM concepts WHERE concept = 'photosynthesis'"
        ).fetchone()
    assert row[0] == 2, "doc_count should count documents, not mentions"


def test_pronoun_subjects_are_not_stored_as_facts(isolated_knowledge_db):
    """An unresolved "it" is not a fact, so relations headed by a pronoun
    must be discarded rather than recorded as a concept named 'it'."""
    extractor.learn_from_text("It contains water. They use energy.", source="p.txt")
    with knowledge.connect() as conn:
        rows = conn.execute(
            "SELECT concept FROM concepts WHERE concept IN ('it', 'they', 'he', 'she')"
        ).fetchall()
    assert rows == []


# --- Composition -----------------------------------------------------------

def test_explanation_mentions_the_concept(isolated_knowledge_db):
    extractor.learn_from_text(SAMPLE, source="sample.txt")
    text = explain.explain_concept("photosynthesis")
    assert "hotosynthesis" in text
    assert "kind of" in text


def test_explanation_is_composed_not_copied(isolated_knowledge_db):
    """The point of this layer: statements are assembled from atomic facts,
    so they should not reproduce source sentences verbatim."""
    extractor.learn_from_text(SAMPLE, source="sample.txt")
    text = explain.explain_concept("photosynthesis", show_counts=False)
    report = measure_novelty(text, CorpusIndex(SAMPLE, n=8))
    assert report.copy_rate == 0.0
    assert report.longest_copy_run < 8


def test_unknown_concept_is_reported_honestly(isolated_knowledge_db):
    extractor.learn_from_text(SAMPLE, source="sample.txt")
    text = explain.explain_concept("tectonics")
    assert "not recorded" in text


def test_unknown_concept_suggests_near_matches(isolated_knowledge_db):
    extractor.learn_from_text(SAMPLE, source="sample.txt")
    text = explain.explain_concept("photosynth")
    assert "photosynthesis" in text


def test_multiword_predicate_is_inflected_on_the_verb_only(isolated_knowledge_db):
    """Regression: suffixing the whole predicate produced "occur ins stage"
    and "mate withs drone"."""
    extractor.learn_from_text(SAMPLE, source="sample.txt")
    text = explain.explain_concept("photosynthesis", show_counts=False)
    assert " ins " not in text
    assert " withs " not in text
    assert " froms " not in text


def test_summarize_knowledge_reports_totals(isolated_knowledge_db):
    extractor.learn_from_text(SAMPLE, source="sample.txt")
    text = explain.summarize_knowledge()
    assert "concepts" in text
    assert "Most frequently discussed" in text
