import torch

from pattern_learner.inference.sampling import (
    apply_temperature, top_k_filter, top_p_filter, sample_next_token,
)


def test_low_temperature_approaches_greedy():
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.5]])
    gen = torch.Generator().manual_seed(0)
    picks = [sample_next_token(logits, temperature=0.01, generator=gen).item() for _ in range(20)]
    assert all(p == 1 for p in picks)  # index 1 has the highest logit


def test_high_temperature_flattens_distribution():
    logits = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    scaled_low = apply_temperature(logits, 0.5)
    scaled_high = apply_temperature(logits, 5.0)
    # Scaling uniform logits doesn't change relative shape, but the effect is
    # visible on non-uniform logits.
    skewed = torch.tensor([[1.0, 3.0]])
    probs_low_t = torch.softmax(apply_temperature(skewed, 0.3), dim=-1)
    probs_high_t = torch.softmax(apply_temperature(skewed, 5.0), dim=-1)
    # Lower temperature should make the distribution more peaked (higher max prob).
    assert probs_low_t.max() > probs_high_t.max()


def test_top_k_restricts_candidates():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
    filtered = top_k_filter(logits, k=2)
    finite_mask = torch.isfinite(filtered)
    assert finite_mask.sum().item() == 2
    # The two surviving entries must be the two largest original logits.
    surviving_idx = finite_mask.nonzero()[:, 1].tolist()
    assert set(surviving_idx) == {0, 1}


def test_top_p_keeps_high_mass_tokens():
    logits = torch.log(torch.tensor([[0.7, 0.2, 0.05, 0.05]]))
    filtered = top_p_filter(logits, p=0.9)
    finite_mask = torch.isfinite(filtered)
    # 0.7 alone is under 0.9; 0.7+0.2=0.9 crosses the threshold, so exactly
    # the top two tokens should survive.
    assert finite_mask.sum().item() == 2


def test_sample_next_token_returns_valid_index():
    logits = torch.randn(3, 10)
    tokens = sample_next_token(logits, temperature=1.0, top_k=5, top_p=0.9)
    assert tokens.shape == (3, 1)
    assert (tokens >= 0).all() and (tokens < 10).all()
