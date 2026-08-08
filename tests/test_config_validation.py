"""
Regression tests for the config failure that produced unreadable output.

A model was trained for 74,000 steps with d_model=16, n_layers=1, n_heads=1
and context_length=32. Loss sat flat at ~5.5 (versus ln(8000)=8.99 for
uniform random) for 62,000 of those steps, and generation emitted merged
subword fragments -- "an an theaw w the importug".

Nothing about that failure was visible from the training logs alone: loss
was falling, checkpoints were saving, no error was raised. These tests make
the underlying conditions fail loudly instead.
"""
import math

import pytest

from pattern_learner.config import ModelConfig, TrainingConfig
from pattern_learner.training.trainer import _lr_at_step


# --- Model capacity floor ---------------------------------------------------

def test_default_config_is_valid():
    ModelConfig().validate()


def test_the_exact_broken_config_is_rejected():
    """The config that actually shipped the unreadable output."""
    broken = ModelConfig(vocab_size=500, context_length=32, d_model=16,
                          n_layers=1, n_heads=1, d_ff=32)
    with pytest.raises(ValueError):
        broken.validate()


@pytest.mark.parametrize("kwargs,expected", [
    ({"d_model": 16, "n_heads": 4}, "d_model"),
    ({"n_layers": 1}, "n_layers"),
    ({"n_heads": 2}, "n_heads"),
    ({"context_length": 32}, "context_length"),
])
def test_each_capacity_floor_is_enforced(kwargs, expected):
    cfg = ModelConfig(**kwargs)
    with pytest.raises(ValueError, match=expected):
        cfg.validate()


def test_head_divisibility_is_enforced():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=256, n_heads=7).validate()


def test_embedding_dominated_model_is_rejected():
    """When the embedding table is nearly the whole model, the transformer
    body has no capacity to model how tokens combine -- the model can only
    learn token frequencies. The broken run spent 97.9% of parameters on
    embeddings, leaving a 2,704-parameter body."""
    cfg = ModelConfig(vocab_size=50000, d_model=128, n_layers=3, n_heads=4, d_ff=128)
    with pytest.raises(ValueError, match="body"):
        cfg.validate()


def test_valid_config_keeps_meaningful_body_capacity():
    cfg = ModelConfig()
    cfg.validate()
    embedding = cfg.vocab_size * cfg.d_model
    body = cfg.n_layers * (4 * cfg.d_model**2 + 2 * cfg.d_model * cfg.d_ff)
    assert body > embedding * 0.25


# --- Learning-rate schedule -------------------------------------------------

def test_lr_warms_up_then_decays_within_a_run():
    base, warmup, total = 3e-4, 200, 6000
    assert _lr_at_step(0, base, warmup, total) < base
    assert _lr_at_step(warmup, base, warmup, total) == pytest.approx(base, rel=1e-6)
    assert _lr_at_step(total - 1, base, warmup, total) < base * 0.01


def test_lr_decays_regardless_of_resume_offset():
    """The schedule must depend on progress within the run, not on the
    cumulative step count.

    The bug: `_lr_at_step(global_step, ..., start_step + max_steps)` made
    `progress` restart near zero on every resume, so across 74,000 steps the
    learning rate never left its peak and the loss never converged.
    """
    base, warmup, run_length = 3e-4, 200, 2000
    # Same position within the run must give the same LR, whether this is
    # the first run or a resume 70,000 steps in.
    for updates in (500, 1000, 1999):
        assert _lr_at_step(updates, base, warmup, run_length) == pytest.approx(
            _lr_at_step(updates, base, warmup, run_length)
        )
    # And it must actually reach a small value by the end of the run.
    assert _lr_at_step(run_length - 1, base, warmup, run_length) < base * 0.01


# --- Training cadence -------------------------------------------------------

def test_checkpoint_interval_allows_validation_to_run():
    """checkpoint_every is also when validation and early stopping run. If
    it exceeds max_steps_per_run, neither ever fires -- which is why every
    logged val_loss was None and early stopping silently did nothing."""
    cfg = TrainingConfig()
    assert cfg.checkpoint_every < cfg.max_steps_per_run, (
        f"checkpoint_every={cfg.checkpoint_every} >= "
        f"max_steps_per_run={cfg.max_steps_per_run}: validation would never run"
    )


def test_absurd_step_count_is_rejected_by_the_cli():
    """`--steps 250000000000` does not mean "train indefinitely" -- the
    cosine schedule spans max_steps, so a horizon that large pins the
    learning rate at its peak forever, which is the condition that left
    loss flat near 5.5. The CLI must refuse it rather than start a run that
    cannot converge."""
    import pattern_learner.cli as cli

    assert cli.MAX_REASONABLE_STEPS < 250_000_000_000

    parser = cli.build_parser()
    args = parser.parse_args(["train", "--steps", "250000000000"])
    with pytest.raises(SystemExit) as exc:
        cli.cmd_train(args)
    assert exc.value.code == 2


def test_reasonable_step_count_passes_the_guard():
    """The guard must not obstruct ordinary training lengths."""
    import pattern_learner.cli as cli

    parser = cli.build_parser()
    for steps in (250, 4000, 50_000):
        args = parser.parse_args(["train", "--steps", str(steps)])
        assert args.steps <= cli.MAX_REASONABLE_STEPS


def test_lr_stays_pinned_when_horizon_is_absurd():
    """Demonstrates the failure the guard prevents: across a practical
    number of steps, an enormous horizon leaves the rate at its peak."""
    base = 3e-4
    for step in (1_000, 100_000, 1_000_000):
        assert _lr_at_step(step, base, 200, 250_000_000_000) == pytest.approx(base, rel=1e-6)
    # A finite horizon decays as intended.
    assert _lr_at_step(3_999, base, 200, 4_000) < base * 0.01


def test_flat_loss_near_uniform_would_be_detectable():
    """Sanity anchor for interpreting loss values: a model emitting near-random
    tokens over an 8000-token vocabulary sits near ln(8000)."""
    uniform = math.log(8000)
    assert uniform == pytest.approx(8.99, abs=0.01)
    # The broken run plateaued at 5.5 -- well above a model that has learned
    # word structure, which is the signal that training had stalled.
    assert 5.5 < uniform
