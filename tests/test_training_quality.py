"""
Tests for the training behaviours that decide whether a run produces a
usable model, as opposed to merely finishing.

Each of these covers a setting that TrainingConfig had documented from the
start but that nothing in the code ever read, or a shortcut that quietly
traded away model quality:

  * random_offsets -- declared in config, never consulted by the dataset, so
    the model only ever saw windows starting at multiples of context_length.
  * seed -- declared, never applied, so no run could be reproduced.
  * validation and shuffling -- switched off entirely on CPU, which also
    disabled early stopping without saying so.
  * early stopping -- fired `patience` evaluations after the best model and
    then saved whatever was current, so the checkpoint left on disk was
    reliably worse than one the run had already produced.
"""
import torch

from pattern_learner import config
from pattern_learner.config import ModelConfig, TrainingConfig
from pattern_learner.tokenizer.train_tokenizer import train_tokenizer
from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer
from pattern_learner.training import trainer as trainer_module
from pattern_learner.training.dataset import CorpusDataset


CORPUS_TEXT = (
    "The quick brown fox runs through the quiet forest at dawn. "
    "Water freezes at zero degrees and boils at one hundred. "
    "Birds build nests in the tall trees beside the river. "
) * 200


def _prepare(tmp_path, monkeypatch, *, train_cfg=None, model_cfg=None):
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(CORPUS_TEXT, encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    train_tokenizer(corpus_path=corpus_path, vocab_size=400, out_path=tokenizer_path)

    model_cfg = model_cfg or ModelConfig(
        vocab_size=400, context_length=32, d_model=16, n_layers=1,
        n_heads=2, d_ff=32, allow_undersized=True,
    )
    train_cfg = train_cfg or TrainingConfig(
        batch_size=4, max_steps_per_run=4, checkpoint_every=100, warmup_steps=1,
    )
    monkeypatch.setattr(config, "MODEL", model_cfg)
    monkeypatch.setattr(config, "TRAIN", train_cfg)
    monkeypatch.setattr(config, "MODEL_CHECKPOINT", tmp_path / "model.pt")
    monkeypatch.setattr(config, "TRAINING_LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(config, "CORPUS_FILE", corpus_path)
    monkeypatch.setattr(config, "TOKENIZER_PATH", tokenizer_path)
    return corpus_path, tokenizer_path


# --- random offsets --------------------------------------------------------

def test_random_offsets_expose_windows_between_chunk_boundaries(tmp_path, monkeypatch):
    """With fixed boundaries a 32-token context makes 31 of every 32 windows
    in the corpus unreachable, and the reachable ones repeat identically on
    every epoch."""
    _prepare(tmp_path, monkeypatch)
    tokenizer = PatternTokenizer(tmp_path / "tokenizer.json")

    fixed = CorpusDataset(tokenizer, split="train", random_offsets=False)
    first_windows = {tuple(fixed[0][0].tolist()) for _ in range(20)}
    assert len(first_windows) == 1, "fixed offsets must be deterministic"

    gen = torch.Generator().manual_seed(0)
    randomized = CorpusDataset(tokenizer, split="train", random_offsets=True,
                                generator=gen)
    sampled = {tuple(randomized[0][0].tolist()) for _ in range(20)}
    assert len(sampled) > 1, "random offsets must vary the window for a given index"


def test_random_offsets_still_yield_correctly_shifted_targets(tmp_path, monkeypatch):
    """Whatever offset is chosen, y must remain x shifted by one token --
    that is the entire training objective."""
    _prepare(tmp_path, monkeypatch)
    tokenizer = PatternTokenizer(tmp_path / "tokenizer.json")
    gen = torch.Generator().manual_seed(1)
    ds = CorpusDataset(tokenizer, split="train", random_offsets=True, generator=gen)

    for _ in range(25):
        x, y = ds[0]
        assert len(x) == len(y) == ds.context_length
        assert torch.equal(x[1:], y[:-1])


def test_validation_ignores_random_offsets(tmp_path, monkeypatch):
    """Validation loss is only comparable across evaluations if it scores the
    same windows every time. Sampling it randomly would make early stopping
    react to sampling noise instead of to the model."""
    _prepare(tmp_path, monkeypatch)
    tokenizer = PatternTokenizer(tmp_path / "tokenizer.json")
    val = CorpusDataset(tokenizer, split="val", random_offsets=True)

    assert val.random_offsets is False
    assert len({tuple(val[0][0].tolist()) for _ in range(10)}) == 1


def test_dataset_defaults_to_the_configured_offset_policy(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch,
             train_cfg=TrainingConfig(batch_size=4, random_offsets=False))
    tokenizer = PatternTokenizer(tmp_path / "tokenizer.json")
    assert CorpusDataset(tokenizer, split="train").random_offsets is False

    monkeypatch.setattr(config, "TRAIN", TrainingConfig(batch_size=4, random_offsets=True))
    assert CorpusDataset(tokenizer, split="train").random_offsets is True


# --- reproducibility -------------------------------------------------------

def test_training_is_reproducible_from_the_configured_seed(tmp_path, monkeypatch):
    """TrainingConfig.seed existed from the beginning and was never applied,
    so two runs of the same configuration produced different models and
    their logged losses could not be compared."""
    losses = []
    for _ in range(2):
        run_dir = tmp_path / f"run{len(losses)}"
        run_dir.mkdir()
        _prepare(run_dir, monkeypatch,
                 train_cfg=TrainingConfig(batch_size=4, max_steps_per_run=5,
                                           checkpoint_every=100, warmup_steps=1,
                                           seed=4242, random_offsets=False))
        losses.append(trainer_module.train(max_steps=5)["train_loss"])

    assert losses[0] == losses[1], "same seed and config must give the same loss"


# --- validation, shuffling and early stopping ------------------------------

def test_validation_split_is_kept_on_cpu(tmp_path, monkeypatch):
    """Validation used to be discarded whenever the device was CPU, which
    silently disabled early stopping along with it -- a CPU run would train
    past the point of improving with nothing in the log to reveal it."""
    monkeypatch.setattr(config, "DEVICE", "cpu")
    _prepare(tmp_path, monkeypatch,
             train_cfg=TrainingConfig(batch_size=4, max_steps_per_run=4,
                                       checkpoint_every=2, warmup_steps=1,
                                       early_stopping=False))
    summary = trainer_module.train(max_steps=4)

    assert summary["val_chunks"] > 0
    assert summary["val_loss"] is not None


def test_early_stopping_saves_the_best_model_not_the_last(tmp_path, monkeypatch):
    """The point of stopping early is to keep the model from before it
    started overfitting. Saving the current weights at that moment keeps the
    one `patience` evaluations *past* the best instead."""
    monkeypatch.setattr(config, "DEVICE", "cpu")
    _prepare(tmp_path, monkeypatch,
             train_cfg=TrainingConfig(batch_size=4, max_steps_per_run=200,
                                       checkpoint_every=2, warmup_steps=1,
                                       early_stopping=True,
                                       early_stopping_patience=1))

    # Force the validation number to get worse after the second evaluation,
    # so early stopping is guaranteed to fire at a known point.
    scores = iter([1.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0])
    monkeypatch.setattr(trainer_module, "evaluate",
                        lambda *a, **k: next(scores, 5.0))

    summary = trainer_module.train(max_steps=200)

    assert summary["stopped_early"] is True
    assert summary["best_val_loss"] == 1.0
    # The checkpoint on disk must be the one that scored best.
    assert summary["end_step"] == summary["best_step"]
    saved = torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=False)
    assert saved["step"] == summary["best_step"]


def test_summary_reports_how_the_run_was_configured(tmp_path, monkeypatch):
    """A run's log entry should say what produced it -- otherwise comparing
    two entries means guessing whether the settings were the same."""
    _prepare(tmp_path, monkeypatch)
    summary = trainer_module.train(max_steps=3)

    assert summary["device"] == str(config.DEVICE)
    assert summary["random_offsets"] is True
    assert summary["seconds_per_step"] is not None
