"""Regression tests for the optimized write/read paths.

These lock in *behaviour*, not speed: the point of the optimizations was
that batching, caching and versioned seeding produce exactly what the naive
per-row version produced. A test that only asserted "it's fast" would pass
happily while silently losing counts.
"""
import numpy as np
import pytest
import torch

from pattern_learner.grammar import store
from pattern_learner.ingestion import state


@pytest.fixture()
def isolated_grammar_db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "GRAMMAR_DB", tmp_path / "grammar_test.sqlite3")
    yield
    store.close_all()


@pytest.fixture()
def isolated_state_db(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "STATE_DB", tmp_path / "state_test.sqlite3")
    yield
    state.close_all()


# --- grammar store ---------------------------------------------------------

def test_bulk_upsert_sums_counts_like_repeated_single_upserts(isolated_grammar_db):
    store.bulk_upsert_counts("pos_ngrams", [((2, "DET|NOUN"), 5, None)])
    store.bulk_upsert_counts("pos_ngrams", [((2, "DET|NOUN"), 3, None)])
    store.upsert_count("pos_ngrams", {"n": 2, "ngram": "DET|NOUN"})

    with store.connect() as conn:
        count = conn.execute(
            "SELECT count FROM pos_ngrams WHERE n = 2 AND ngram = 'DET|NOUN'"
        ).fetchone()[0]
    assert count == 9


def test_bulk_upsert_keeps_first_seen_example(isolated_grammar_db):
    store.bulk_upsert_counts("dependency_patterns", [(("VERB", "nsubj", "NOUN"), 1, "dog -nsubj-> barks")])
    store.bulk_upsert_counts("dependency_patterns", [(("VERB", "nsubj", "NOUN"), 1, "cat -nsubj-> sleeps")])
    with store.connect() as conn:
        example = conn.execute(
            "SELECT example FROM dependency_patterns WHERE relation = 'nsubj'"
        ).fetchone()[0]
    assert example == "dog -nsubj-> barks"


def test_bulk_upsert_of_empty_batch_is_a_noop(isolated_grammar_db):
    assert store.bulk_upsert_counts("pos_ngrams", []) == 0


def test_meta_counter_accumulates(isolated_grammar_db):
    store.bump_meta_counter("sentences_seen", by=4)
    store.bump_meta_counter("sentences_seen", by=6)
    assert store.stats()["sentences_seen"] == 10


def test_seed_version_bump_resyncs_existing_database(isolated_grammar_db, monkeypatch):
    """The bug this guards: seeding used to be once-only, keyed on a boolean
    'seeded' marker, so any rule added to seed_rules.py afterwards was never
    inserted into a database that already existed."""
    import pattern_learner.grammar.seed_rules as seed_rules_module

    store.ensure_seeded()
    before = store.stats()["seed_rules"]

    extra = ("test_category", "test_rule", "An added rule.", "Yes.", "Not: no.", "PATTERN")
    monkeypatch.setattr(store, "SEED_RULES", list(store.SEED_RULES) + [extra])
    monkeypatch.setattr(seed_rules_module, "SEED_VERSION",
                        seed_rules_module.SEED_VERSION + 1)

    store.ensure_seeded()
    assert store.stats()["seed_rules"] == before + 1
    assert store.get_rules_by_category("test_category")[0][1] == "test_rule"


def test_ensure_seeded_populates_counter_examples(isolated_grammar_db):
    store.ensure_seeded()
    rules = store.get_rules_by_category("tense")
    assert rules, "tense rules should exist"
    # Every row is the full 6-column shape, and at least some carry the
    # counter-example that makes a rule checkable rather than merely readable.
    assert all(len(r) == 6 for r in rules)
    assert any(r[4] for r in rules)


# --- ingestion state -------------------------------------------------------

def test_known_hashes_matches_is_ingested(tmp_path, isolated_state_db):
    paths = []
    for i in range(3):
        p = tmp_path / f"doc{i}.txt"
        p.write_text(f"content number {i}", encoding="utf-8")
        paths.append(p)

    hashes = [state.hash_file(p) for p in paths]
    state.mark_ingested(hashes[0], paths[0], 10)
    state.mark_ingested(hashes[1], paths[1], 10, status="error")

    known = state.known_hashes()
    assert known == {hashes[0]}
    assert state.is_ingested(hashes[0]) and hashes[0] in known
    assert not state.is_ingested(hashes[1]) and hashes[1] not in known
    assert not state.is_ingested(hashes[2]) and hashes[2] not in known


def test_hash_cache_invalidates_when_content_changes(tmp_path):
    p = tmp_path / "doc.txt"
    p.write_text("first version", encoding="utf-8")
    first = state.hash_file(p)
    assert state.hash_file(p) == first  # served from cache

    # A rewrite changes both size and mtime, so the memo key changes too.
    p.write_text("a completely different second version", encoding="utf-8")
    assert state.hash_file(p) != first
    assert state.hash_file(p) == state.hash_file(p, use_cache=False)


# --- dataset ---------------------------------------------------------------

class _FakeTokenizer:
    """Deterministic stand-in: one id per character, so expectations about
    token counts are exact and no BPE training is needed."""
    vocab_size = 256
    source_path = None

    def encode(self, text, add_special_tokens=True):
        return [ord(c) % 256 for c in text]

    def encode_batch(self, texts, add_special_tokens=True):
        return [self.encode(t, add_special_tokens) for t in texts]


def test_token_cache_round_trips_and_invalidates(tmp_path):
    from pattern_learner.training import dataset as ds_module

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello world " * 200, encoding="utf-8")
    tok = _FakeTokenizer()

    first = ds_module.load_corpus_ids(tok, corpus)
    npy, meta = ds_module._cache_paths(corpus)
    assert npy.exists() and meta.exists()

    cached = ds_module.load_corpus_ids(tok, corpus)
    assert np.array_equal(first, cached)

    # Changing the corpus must invalidate the cache rather than serve stale
    # tokens -- otherwise continual learning would train forever on the
    # corpus as it stood the first time it was tokenized.
    corpus.write_text("completely different text " * 200, encoding="utf-8")
    updated = ds_module.load_corpus_ids(tok, corpus)
    assert not np.array_equal(first, updated)


def test_chunked_encoding_matches_single_pass(tmp_path):
    from pattern_learner.training import dataset as ds_module

    text = "\n\n".join(f"Paragraph number {i} with some words in it." for i in range(500))
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(text, encoding="utf-8")
    tok = _FakeTokenizer()

    chunked = ds_module.load_corpus_ids(tok, corpus, use_cache=False)
    assert list(chunked) == tok.encode(text)


def test_sample_batch_shapes_and_next_token_alignment(tmp_path):
    from pattern_learner.training.dataset import CorpusDataset

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("abcdefghij" * 500, encoding="utf-8")
    ds = CorpusDataset(_FakeTokenizer(), context_length=16, corpus_path=corpus,
                        use_cache=False)

    g = torch.Generator().manual_seed(0)
    x, y = ds.sample_batch(4, generator=g)
    assert x.shape == (4, 16) and y.shape == (4, 16)
    assert x.dtype == torch.int64 and y.dtype == torch.int64
    # y is x shifted by one: that's the whole training objective.
    assert torch.equal(x[:, 1:], y[:, :-1])

    x2, _ = ds.sample_batch(4, generator=g, random_offsets=False)
    assert x2.shape == (4, 16)


# --- kv cache --------------------------------------------------------------

def test_kv_cache_growth_preserves_history():
    """The cache now appends into a doubling buffer instead of torch.cat-ing
    a fresh tensor each step; the exposed view must still be exactly the
    concatenation of everything written."""
    from pattern_learner.model.attention import KVCache

    cache = KVCache(initial_capacity=2)
    written = []
    for _ in range(9):  # forces several doublings past the initial capacity
        k = torch.randn(1, 2, 1, 4)
        written.append(k)
        cache.update(k, k)

    assert len(cache) == 9
    assert torch.equal(cache.k, torch.cat(written, dim=2))
    assert torch.equal(cache.v, torch.cat(written, dim=2))


def test_kv_cache_accepts_multi_token_prime():
    from pattern_learner.model.attention import KVCache

    cache = KVCache(initial_capacity=4)
    prompt = torch.randn(1, 2, 7, 4)   # priming pass longer than capacity
    cache.update(prompt, prompt)
    step = torch.randn(1, 2, 1, 4)
    k, _ = cache.update(step, step)

    assert k.shape[2] == 8
    assert torch.equal(k, torch.cat([prompt, step], dim=2))
