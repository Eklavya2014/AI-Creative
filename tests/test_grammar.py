import pytest

from pattern_learner import config
from pattern_learner.grammar import store, extractor
from pattern_learner.grammar.seed_rules import ALL_RULES, IRREGULAR_VERBS, rules_by_tier


@pytest.fixture()
def isolated_grammar_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "GRAMMAR_DB", tmp_path / "grammar_test.sqlite3")
    return config.GRAMMAR_DB


# --- Seed knowledge integrity ----------------------------------------------

def test_rule_ids_are_unique():
    ids = [r.rule_id for r in ALL_RULES]
    assert len(ids) == len(set(ids))


def test_related_links_all_resolve():
    """A `related` entry pointing at a nonexistent rule_id would silently
    break rule cross-referencing, so treat it as a hard error."""
    ids = {r.rule_id for r in ALL_RULES}
    dangling = [(r.rule_id, rel) for r in ALL_RULES for rel in r.related if rel not in ids]
    assert dangling == []


def test_every_rule_has_explanation_and_example():
    for rule in ALL_RULES:
        assert rule.explanation.strip(), f"{rule.rule_id} has no explanation"
        assert rule.correct, f"{rule.rule_id} has no correct example"
        assert rule.tier in (1, 2, 3)


def test_all_tiers_populated():
    for tier in (1, 2, 3):
        assert len(rules_by_tier(tier)) > 5


# --- Database seeding -------------------------------------------------------

def test_seeding_populates_rules_and_reference_tables(isolated_grammar_db):
    assert store.ensure_seeded() is True
    s = store.stats()
    assert s["seed_rules"] == len(ALL_RULES)
    assert s["irregular_verbs"] == len(IRREGULAR_VERBS)
    assert s["irregular_plurals"] > 40


def test_seeding_is_idempotent(isolated_grammar_db):
    assert store.ensure_seeded() is True
    assert store.ensure_seeded() is False   # already at current SEED_VERSION
    assert store.stats()["seed_rules"] == len(ALL_RULES)


def test_get_rules_filters_by_category_and_tier(isolated_grammar_db):
    store.ensure_seeded()
    tense = store.get_rules(category="tense")
    assert tense and all(r["category"] == "tense" for r in tense)
    tier1 = store.get_rules(tier=1)
    assert tier1 and all(r["tier"] == 1 for r in tier1)


def test_rule_round_trips_examples_and_related(isolated_grammar_db):
    store.ensure_seeded()
    rule = store.get_rule("agreement.subject_verb.basic")
    assert rule is not None
    assert "The dog barks." in rule["correct"]
    assert "The dog bark." in rule["incorrect"]
    assert "agreement.collective" in rule["related"]


def test_reference_lookups(isolated_grammar_db):
    store.ensure_seeded()
    assert store.lookup_irregular_verb("go") == ("went", "gone")
    assert store.lookup_irregular_plural("child") == "children"
    assert store.lookup_irregular_verb("notaverb") is None


def test_search_rules(isolated_grammar_db):
    store.ensure_seeded()
    assert any("apostrophe" in r["rule_id"] for r in store.search_rules("apostrophe"))


def test_most_common_rejects_arbitrary_table_names(isolated_grammar_db):
    """most_common interpolates its table name into SQL, so it must only
    accept a fixed allowlist."""
    store.ensure_seeded()
    with pytest.raises(ValueError):
        store.most_common("grammar_rules; DROP TABLE grammar_rules")


# --- Learned statistics -----------------------------------------------------

def test_learn_from_text_extracts_patterns(isolated_grammar_db):
    summary = extractor.learn_from_text("The quick fox runs. The dog barks loudly at the moon.")
    assert summary["sentences"] == 2
    assert summary["ngrams"] > 0
    assert summary["dependencies"] > 0

    s = store.stats()
    assert s["learned_pos_ngrams"] > 0
    assert s["sentences_seen"] == 2


def test_counts_accumulate_across_calls(isolated_grammar_db):
    extractor.learn_from_text("The dog runs.")
    extractor.learn_from_text("The dog runs.")
    assert store.ngram_is_attested(["DET", "NOUN"]) >= 2
    assert store.stats()["sentences_seen"] == 2


def test_root_token_is_not_recorded_as_its_own_dependency(isolated_grammar_db):
    """spaCy Token objects are transient proxies, so `token.head is token`
    is always False -- including for a ROOT token that is its own head.
    Using identity here previously recorded a bogus self-dependency for
    every sentence root."""
    extractor.learn_from_text("The dog runs quickly.")
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT head_pos, relation, child_pos FROM dependency_patterns WHERE relation = 'ROOT'"
        ).fetchall()
    assert rows == []


def test_bulk_merge_is_atomic_increment(isolated_grammar_db):
    store.ensure_seeded()
    store.bulk_merge_counts(pos_ngrams={(2, "DET|NOUN"): 3})
    store.bulk_merge_counts(pos_ngrams={(2, "DET|NOUN"): 4})
    assert store.ngram_is_attested(["DET", "NOUN"]) == 7


def test_long_text_is_chunked_not_truncated(isolated_grammar_db):
    """Documents longer than the spaCy chunk size must be fully analysed,
    not silently cut off at the first chunk."""
    sentence = "The scientist observed the reaction carefully. "
    long_text = sentence * 4000          # well over the 80k-char chunk size
    assert len(long_text) > 100_000
    summary = extractor.learn_from_text(long_text)
    assert summary["sentences"] > 3000
