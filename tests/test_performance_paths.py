"""Regression tests for the optimized write/read paths.

These lock in *behaviour*, not speed. The optimizations here (batched
counter merges, the on-disk token cache, the growable KV cache, the memoised
file hash) are all "same answer, less work" changes, so the useful test is
that the fast path still produces exactly what the slow one did. A test that
only asserted "it's fast" would pass happily while silently losing counts.
"""
import numpy as np
import pytest
import torch

import pattern_learner.config as config
from pattern_learner.grammar import store
from pattern_learner.ingestion import state


@pytest.fixture()
def isolated_grammar_db(tmp_path, monkeypatch):
    # store.connect() reads config.GRAMMAR_DB at call time, so patching the
    # config module is what redirects the whole layer at a temp database.
    monkeypatch.setattr(config, "GRAMMAR_DB", tmp_path / "grammar_test.sqlite3")
    return config.GRAMMAR_DB


@pytest.fixture()
def isolated_state_db(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "STATE_DB", tmp_path / "state_test.sqlite3")
    yield
    state.close_all()


# --- grammar store: batched counter merges ---------------------------------

def test_bulk_merge_accumulates_across_calls(isolated_grammar_db):
    """Counts must add up across documents, not overwrite.

    This is the property that makes in-memory aggregation safe: the extractor
    counts a whole document locally and merges once, so the merge has to be
    an atomic insert-or-increment.
    """
    store.bulk_merge_counts(pos_ngrams={(2, "DET|NOUN"): 5})
    store.bulk_merge_counts(pos_ngrams={(2, "DET|NOUN"): 3})

    with store.connect() as conn:
        count = conn.execute(
            "SELECT count FROM pos_ngrams WHERE n = 2 AND ngram = 'DET|NOUN'"
        ).fetchone()[0]
    assert count == 8


def test_bulk_merge_handles_every_table_in_one_transaction(isolated_grammar_db):
    store.bulk_merge_counts(
        pos_ngrams={(2, "DET|NOUN"): 2, (3, "DET|ADJ|NOUN"): 1},
        dependencies={("VERB", "nsubj", "NOUN"): 4},
        templates={"DET|NOUN|VERB": 3},
        vocabulary={("dog", "NOUN"): 7},
        examples={"dep:VERB:nsubj:NOUN": "dog -nsubj-> barks"},
        sentences_seen=9,
    )
    s = store.stats()
    assert s["learned_pos_ngrams"] == 2
    assert s["learned_dependency_patterns"] == 1
    assert s["learned_sentence_templates"] == 1
    assert s["vocabulary_entries"] == 1
    assert s["sentences_seen"] == 9

    with store.connect() as conn:
        example = conn.execute(
            "SELECT example FROM dependency_patterns WHERE relation = 'nsubj'"
        ).fetchone()[0]
    assert example == "dog -nsubj-> barks"


def test_bulk_merge_of_nothing_is_a_noop(isolated_grammar_db):
    store.ensure_seeded()
    before = store.stats()
    store.bulk_merge_counts()
    assert store.stats() == before


def test_sentences_seen_accumulates(isolated_grammar_db):
    store.bulk_merge_counts(sentences_seen=4)
    store.bulk_merge_counts(sentences_seen=6)
    assert store.stats()["sentences_seen"] == 10


# --- grammar store: versioned seeding ---------------------------------------

def test_seeding_is_idempotent_but_forceable(isolated_grammar_db):
    """Seeding used to be once-only, keyed on a boolean marker, so any rule
    added to seed_rules.py afterwards was never inserted into a database that
    already existed. It's versioned now, and `force` re-syncs on demand."""
    assert store.ensure_seeded() is True          # first run actually seeds
    count = store.stats()["seed_rules"]
    assert count > 0

    assert store.ensure_seeded() is False         # already at this version
    assert store.stats()["seed_rules"] == count

    assert store.ensure_seeded(force=True) is True
    assert store.stats()["seed_rules"] == count   # re-seed, not duplicate


def test_seeded_rules_carry_counter_examples(isolated_grammar_db):
    """Counter-examples are what make the base usable for *checking* text
    rather than only describing it -- grammar/checker.py reads them."""
    store.ensure_seeded()
    rules = store.get_rules(category="agreement")
    assert rules, "expected seeded agreement rules"
    assert any(r["incorrect"] for r in rules)


# --- ingestion state --------------------------------------------------------

def test_known_hashes_matches_is_ingested(tmp_path, isolated_state_db):
    """The watch loop pulls the whole ingested set in one query instead of
    one query per file; the two views must agree exactly."""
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
    """hash_file memoises on (path, size, mtime). Dedup is still content-
    addressed, so the memo must never mask a real content change."""
    p = tmp_path / "doc.txt"
    p.write_text("first version", encoding="utf-8")
    first = state.hash_file(p)
    assert state.hash_file(p) == first  # served from the memo

    p.write_text("a completely different second version", encoding="utf-8")
    assert state.hash_file(p) != first
    assert state.hash_file(p) == state.hash_file(p, use_cache=False)


# --- dataset: token cache and chunked encoding ------------------------------

class _FakeTokenizer:
    """Deterministic stand-in: one id per character, so token counts are
    exact and no BPE training is needed."""
    vocab_size = 256
    source_path = None

    def encode(self, text, add_special_tokens=True):
        return [ord(c) % 256 for c in text]

    def encode_batch(self, texts, add_special_tokens=True):
        return [self.encode(t, add_special_tokens) for t in texts]


def test_token_cache_round_trips_and_invalidates(tmp_path):
    from pattern_learner.training import dataset as ds_module

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello world\n" * 200, encoding="utf-8")
    tok = _FakeTokenizer()

    first = ds_module._load_or_build_token_cache(tok, corpus)
    assert ds_module._cache_path(corpus).exists()

    cached = ds_module._load_or_build_token_cache(tok, corpus)
    assert np.array_equal(first, cached)

    # A changed corpus must invalidate rather than serve stale tokens --
    # otherwise continual learning trains forever on the first snapshot.
    corpus.write_text("completely different text\n" * 200, encoding="utf-8")
    updated = ds_module._load_or_build_token_cache(tok, corpus)
    assert not np.array_equal(first, updated)


def test_token_cache_invalidates_when_tokenizer_changes(tmp_path):
    """Retraining the tokenizer produces different merges at the same
    vocab_size, so ids from the old tokenizer now mean different words.
    Keying on vocab_size alone would happily serve them."""
    from pattern_learner.training import dataset as ds_module

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello world\n" * 200, encoding="utf-8")

    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text("{}", encoding="utf-8")

    class _Tok(_FakeTokenizer):
        source_path = tok_file

    ds_module._load_or_build_token_cache(_Tok(), corpus)

    # Same vocab_size, different tokenizer file -> must not hit the cache.
    tok_file.write_text('{"different": true}', encoding="utf-8")

    class _Shifted(_Tok):
        def encode(self, text, add_special_tokens=True):
            return [(ord(c) + 1) % 256 for c in text]

        def encode_batch(self, texts, add_special_tokens=True):
            return [self.encode(t) for t in texts]

    refreshed = ds_module._load_or_build_token_cache(_Shifted(), corpus)
    assert list(refreshed[:5]) == [(ord(c) + 1) % 256 for c in "hello"]


def test_chunked_encoding_matches_single_pass(tmp_path):
    """Chunking exists to bound peak memory; it must not change the tokens."""
    from pattern_learner.training import dataset as ds_module

    text = "\n".join(f"Line number {i} with some words in it." for i in range(2000))
    tok = _FakeTokenizer()

    chunked = ds_module._encode_in_chunks(tok, text, chunk_chars=1000)
    assert chunked == tok.encode(text)


def test_train_val_split_is_disjoint_and_contiguous(tmp_path):
    """Validation is a contiguous tail, not a random sample: random chunks
    would sit adjacent to training text from the same document, and the
    model can memorize across that boundary."""
    from pattern_learner.training.dataset import CorpusDataset

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("abcdefghij" * 500, encoding="utf-8")
    tok = _FakeTokenizer()

    full = CorpusDataset(tok, context_length=16, corpus_path=corpus, split="all")
    train = CorpusDataset(tok, context_length=16, corpus_path=corpus, split="train")
    val = CorpusDataset(tok, context_length=16, corpus_path=corpus, split="val")

    assert len(train) + len(val) == len(full)
    assert len(train) > 0 and len(val) > 0

    x, y = train[0]
    assert x.shape == (16,) and y.shape == (16,)
    # y is x shifted by one: that's the whole training objective.
    assert torch.equal(x[1:], y[:-1])


# --- kv cache ---------------------------------------------------------------

def test_kv_cache_growth_preserves_history():
    """The cache appends into a doubling buffer instead of torch.cat-ing a
    fresh tensor per token (which made generation O(n^2) in memory traffic).
    The exposed view must still equal the plain concatenation."""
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
