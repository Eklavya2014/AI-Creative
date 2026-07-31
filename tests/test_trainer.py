"""
Regression test for a real bug caught during manual smoke testing: with a
small/early corpus, len(dataset) can be smaller than the configured batch
size. If the DataLoader used drop_last=True unconditionally, that combo
silently produces zero batches per epoch, and the training loop's
`while steps_this_run < max_steps: for batch in loader: ...` would spin
forever since the inner for-loop never executes. This test locks in the
fix (trainer.py clamps the effective batch size).

It also exercises the config-resolution fix: dataset.py, tokenizer_wrapper.py,
and trainer.py used to bind config singletons as *default parameter values*
(evaluated once at import time), which meant patching pattern_learner.config
after import had no effect. They now resolve config.* at call time, which is
what makes patching pattern_learner.config directly (below) actually work.
"""
import time

import torch

from pattern_learner import config
from pattern_learner.config import ModelConfig, TrainingConfig
from pattern_learner.model.transformer import PatternLearnerTransformer
from pattern_learner.tokenizer.train_tokenizer import train_tokenizer
from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer
from pattern_learner.training import trainer as trainer_module


def test_load_or_init_model_recovers_from_vocab_size_change(tmp_path, monkeypatch):
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("A short sentence here. " * 20, encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    train_tokenizer(corpus_path=corpus_path, vocab_size=120, out_path=tokenizer_path)

    # Load the tokenizer from the path built above. Constructing
    # PatternTokenizer() before TOKENIZER_PATH is patched silently picks up
    # the real 8000-token tokenizer from checkpoints/, so the assertions
    # below were measuring the wrong vocabulary.
    tokenizer = PatternTokenizer(tokenizer_path)
    legacy_checkpoint = tmp_path / "legacy_model.pt"
    legacy_cfg = ModelConfig(vocab_size=100, context_length=16, d_model=8,
                             n_layers=1, n_heads=2, d_ff=16, allow_undersized=True)
    legacy_model = PatternLearnerTransformer(legacy_cfg)
    torch.save({"model_state": legacy_model.state_dict(), "step": 7,
                "optimizer_state": {}, "config": legacy_cfg.__dict__}, legacy_checkpoint)

    monkeypatch.setattr(config, "MODEL", ModelConfig(vocab_size=120, context_length=16,
                                                      d_model=8, n_layers=1, n_heads=2, d_ff=16, allow_undersized=True))
    monkeypatch.setattr(config, "MODEL_CHECKPOINT", legacy_checkpoint)
    monkeypatch.setattr(config, "TOKENIZER_PATH", tokenizer_path)
    monkeypatch.setattr(config, "CORPUS_FILE", corpus_path)

    model, start_step = trainer_module.load_or_init_model(tokenizer, legacy_checkpoint)

    # The tokenizer is the source of truth for vocabulary size, so the model
    # must be built to match it rather than to the configured guess. Note
    # byte-level BPE cannot go below ~260 tokens regardless of the requested
    # size (256 byte values plus specials), so assert against what the
    # tokenizer actually produced instead of the number requested.
    assert start_step == 7
    assert tokenizer.vocab_size >= 256
    assert model.cfg.vocab_size == tokenizer.vocab_size
    assert model.token_emb.weight.shape[0] == tokenizer.vocab_size


def test_train_completes_on_tiny_corpus_without_hanging(tmp_path, monkeypatch):
    corpus_path = tmp_path / "corpus.txt"
    # Small corpus -> few chunks -> len(dataset) will be much smaller than
    # the default batch_size of 16.
    corpus_path.write_text(
        "The quick fox runs through the forest. " * 40, encoding="utf-8"
    )

    tokenizer_path = tmp_path / "tokenizer.json"
    train_tokenizer(corpus_path=corpus_path, vocab_size=300, out_path=tokenizer_path)

    tiny_model_cfg = ModelConfig(vocab_size=300, context_length=32, d_model=16,
                                  n_layers=1, n_heads=2, d_ff=32, allow_undersized=True)
    tiny_train_cfg = TrainingConfig(batch_size=16, max_steps_per_run=3,
                                     checkpoint_every=100, warmup_steps=1)

    monkeypatch.setattr(config, "MODEL", tiny_model_cfg)
    monkeypatch.setattr(config, "TRAIN", tiny_train_cfg)
    monkeypatch.setattr(config, "MODEL_CHECKPOINT", tmp_path / "model.pt")
    monkeypatch.setattr(config, "TRAINING_LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(config, "CORPUS_FILE", corpus_path)
    monkeypatch.setattr(config, "TOKENIZER_PATH", tokenizer_path)

    start = time.time()
    summary = trainer_module.train(max_steps=3)
    elapsed = time.time() - start

    assert summary["steps_run"] == 3
    assert elapsed < 30, "training on a tiny corpus should finish in seconds, not hang"


def test_effective_batch_size_never_exceeds_dataset_size(tmp_path, monkeypatch):
    """A dataset with only 1-2 chunks and a configured batch_size of 16
    used to mean drop_last=True discarded every batch, so the training
    loop's inner `for x, y in loader` never ran and steps_this_run stayed
    at 0 forever. Confirm a tiny corpus still makes measurable step
    progress within a bounded number of iterations."""
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("A short sentence here. " * 10, encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    train_tokenizer(corpus_path=corpus_path, vocab_size=100, out_path=tokenizer_path)

    monkeypatch.setattr(config, "MODEL", ModelConfig(vocab_size=100, context_length=16,
                                                      d_model=8, n_layers=1, n_heads=2, d_ff=16, allow_undersized=True))
    monkeypatch.setattr(config, "TRAIN", TrainingConfig(batch_size=16, max_steps_per_run=2,
                                                         checkpoint_every=100, warmup_steps=1))
    monkeypatch.setattr(config, "MODEL_CHECKPOINT", tmp_path / "model2.pt")
    monkeypatch.setattr(config, "TRAINING_LOG", tmp_path / "log2.jsonl")
    monkeypatch.setattr(config, "CORPUS_FILE", corpus_path)
    monkeypatch.setattr(config, "TOKENIZER_PATH", tokenizer_path)

    summary = trainer_module.train(max_steps=2)
    assert summary["steps_run"] == 2


def test_gradient_accumulation_processes_multiple_batches_before_step(tmp_path, monkeypatch):
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("A short sentence here. " * 30, encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    train_tokenizer(corpus_path=corpus_path, vocab_size=100, out_path=tokenizer_path)

    monkeypatch.setattr(config, "MODEL", ModelConfig(vocab_size=100, context_length=16,
                                                      d_model=8, n_layers=1, n_heads=2, d_ff=16, allow_undersized=True))
    monkeypatch.setattr(config, "TRAIN", TrainingConfig(batch_size=4, max_steps_per_run=1,
                                                         checkpoint_every=100, warmup_steps=1,
                                                         gradient_accumulation_steps=2))
    monkeypatch.setattr(config, "MODEL_CHECKPOINT", tmp_path / "model3.pt")
    monkeypatch.setattr(config, "TRAINING_LOG", tmp_path / "log3.jsonl")
    monkeypatch.setattr(config, "CORPUS_FILE", corpus_path)
    monkeypatch.setattr(config, "TOKENIZER_PATH", tokenizer_path)

    summary = trainer_module.train(max_steps=1)
    assert summary["steps_run"] == 1
    assert summary["batches_processed"] >= 2


def test_large_corpus_is_tokenized_in_chunks(tmp_path):
    """Encoding a multi-megabyte corpus in one call exhausts memory and gets
    the process killed with no traceback -- observed on a 42 MB corpus,
    where it silently killed both `status` and training. Chunking must
    bound peak memory while producing the identical token sequence."""
    from pattern_learner.training.dataset import _encode_in_chunks

    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("The quick brown fox jumps over the lazy dog.\n" * 4000,
                            encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    train_tokenizer(corpus_path=corpus_path, vocab_size=500, out_path=tokenizer_path)
    tokenizer = PatternTokenizer(tokenizer_path)

    text = corpus_path.read_text(encoding="utf-8")
    whole = tokenizer.encode(text, add_special_tokens=False)
    chunked = _encode_in_chunks(tokenizer, text, chunk_chars=5_000)

    assert chunked == whole, "chunked encoding must match single-call encoding exactly"
    assert len(chunked) > 0


def test_chunked_encoding_handles_text_without_newlines(tmp_path):
    """Chunk boundaries prefer newlines, but text without any must still
    encode correctly rather than loop or drop content."""
    from pattern_learner.training.dataset import _encode_in_chunks

    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("abcdefghij" * 2000, encoding="utf-8")
    tokenizer_path = tmp_path / "tok.json"
    train_tokenizer(corpus_path=corpus_path, vocab_size=300, out_path=tokenizer_path)
    tokenizer = PatternTokenizer(tokenizer_path)

    text = corpus_path.read_text(encoding="utf-8")
    chunked = _encode_in_chunks(tokenizer, text, chunk_chars=1_000)
    assert len(chunked) > 0
    assert tokenizer.decode(chunked).replace(" ", "") == text.replace(" ", "")


def test_token_cache_hit_avoids_reencoding(tmp_path, monkeypatch):
    """A second load against an unchanged corpus must return the cached
    array rather than re-running the tokenizer."""
    import numpy as np
    from pattern_learner.training import dataset as dataset_module

    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("A short sentence here. " * 30, encoding="utf-8")
    tokenizer_path = tmp_path / "tok.json"
    train_tokenizer(corpus_path=corpus_path, vocab_size=200, out_path=tokenizer_path)
    tokenizer = PatternTokenizer(tokenizer_path)

    first = dataset_module.load_or_build_token_cache(tokenizer, corpus_path)
    cache_file = dataset_module._cache_path(corpus_path)
    assert cache_file.exists()

    calls = []
    real_encode = dataset_module._encode_in_chunks
    monkeypatch.setattr(dataset_module, "_encode_in_chunks",
                         lambda *a, **k: calls.append(1) or real_encode(*a, **k))

    second = dataset_module.load_or_build_token_cache(tokenizer, corpus_path)
    assert calls == [], "a warm cache hit must not re-tokenize"
    assert np.array_equal(first, second)


def test_token_cache_rebuilds_when_corpus_content_changes(tmp_path):
    """Editing the corpus (even a size-preserving edit) must invalidate the
    cache rather than silently serving stale tokens."""
    import time
    from pattern_learner.training import dataset as dataset_module

    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("Alpha beta gamma delta epsilon. " * 20, encoding="utf-8")
    tokenizer_path = tmp_path / "tok.json"
    train_tokenizer(corpus_path=corpus_path, vocab_size=200, out_path=tokenizer_path)
    tokenizer = PatternTokenizer(tokenizer_path)

    first = dataset_module.load_or_build_token_cache(tokenizer, corpus_path)

    time.sleep(0.01)
    corpus_path.write_text("Zulu yankee xray whiskey victor. " * 20, encoding="utf-8")
    second = dataset_module.load_or_build_token_cache(tokenizer, corpus_path)

    assert list(first) != list(second)


def test_train_reports_val_loss_and_saves_best_checkpoint(tmp_path, monkeypatch):
    """Regression test: trainer.train() used to unconditionally set
    val_dataset = None on CPU, so val_loss/early stopping never worked in
    this project's own default environment. A corpus large enough to hold
    out a split must produce a non-None val_loss and a separate
    model.best.pt checkpoint."""
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("The quick fox runs through the forest. " * 400, encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    train_tokenizer(corpus_path=corpus_path, vocab_size=300, out_path=tokenizer_path)

    tiny_model_cfg = ModelConfig(vocab_size=300, context_length=32, d_model=16,
                                  n_layers=1, n_heads=2, d_ff=32, allow_undersized=True)
    tiny_train_cfg = TrainingConfig(batch_size=4, max_steps_per_run=4,
                                     checkpoint_every=2, warmup_steps=1,
                                     early_stopping=False)
    checkpoint_path = tmp_path / "model.pt"

    monkeypatch.setattr(config, "MODEL", tiny_model_cfg)
    monkeypatch.setattr(config, "TRAIN", tiny_train_cfg)
    monkeypatch.setattr(config, "MODEL_CHECKPOINT", checkpoint_path)
    monkeypatch.setattr(config, "TRAINING_LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(config, "CORPUS_FILE", corpus_path)
    monkeypatch.setattr(config, "TOKENIZER_PATH", tokenizer_path)
    monkeypatch.setattr(config, "DEVICE", "cpu")

    summary = trainer_module.train(max_steps=4)

    assert summary["val_chunks"] > 0, "corpus this size should hold out a validation split"
    assert summary["val_loss"] is not None, "CPU runs must not silently disable validation"
    assert (tmp_path / "model.best.pt").exists(), "best checkpoint must be tracked separately"


def test_token_cache_survives_corrupted_cache_file(tmp_path, caplog):
    """A truncated/corrupt cache file must trigger a rebuild, not a crash,
    and should log a warning rather than fail silently."""
    from pattern_learner.training import dataset as dataset_module

    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("A short sentence here. " * 20, encoding="utf-8")
    tokenizer_path = tmp_path / "tok.json"
    train_tokenizer(corpus_path=corpus_path, vocab_size=200, out_path=tokenizer_path)
    tokenizer = PatternTokenizer(tokenizer_path)

    cache_file = dataset_module._cache_path(corpus_path)
    cache_file.write_bytes(b"not a valid npy file")

    with caplog.at_level("WARNING", logger="pattern_learner.dataset"):
        ids = dataset_module.load_or_build_token_cache(tokenizer, corpus_path)
    assert len(ids) > 0
    assert any("unreadable" in r.message for r in caplog.records)
