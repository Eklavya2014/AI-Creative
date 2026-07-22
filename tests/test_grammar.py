import pytest

from pattern_learner.grammar import store, extractor


@pytest.fixture()
def isolated_grammar_db(tmp_path, monkeypatch):
    db_path = tmp_path / "grammar_test.sqlite3"
    monkeypatch.setattr(store, "GRAMMAR_DB", db_path)
    return db_path


def test_seed_rules_populate(isolated_grammar_db):
    store.ensure_seeded()
    s = store.stats()
    assert s["seed_rules"] > 30  # we curated ~50 rules
    rules = store.get_rules_by_category("tense")
    names = {r[1] for r in rules}
    assert "simple_present" in names
    assert "past_perfect_continuous" in names


def test_ensure_seeded_is_idempotent(isolated_grammar_db):
    store.ensure_seeded()
    count_1 = store.stats()["seed_rules"]
    store.ensure_seeded()  # calling twice must not duplicate rows
    count_2 = store.stats()["seed_rules"]
    assert count_1 == count_2


def test_learn_from_text_extracts_patterns(isolated_grammar_db):
    text = "The quick fox runs. The dog barks loudly at the moon."
    summary = extractor.learn_from_text(text, source="test")
    assert summary["sentences"] == 2
    assert summary["ngrams"] > 0
    assert summary["dependencies"] > 0

    s = store.stats()
    assert s["learned_pos_ngrams"] > 0
    assert s["sentences_seen"] == 2


def test_repeated_learning_increments_counts(isolated_grammar_db):
    text = "The dog runs."
    extractor.learn_from_text(text)
    extractor.learn_from_text(text)  # same sentence again

    with store.connect() as conn:
        row = conn.execute(
            "SELECT count FROM pos_ngrams WHERE ngram = 'DET|NOUN' AND n = 2"
        ).fetchone()
    assert row is not None
    assert row[0] >= 2
