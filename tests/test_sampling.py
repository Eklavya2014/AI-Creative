import torch

from pattern_learner.inference.sampling import (
    apply_temperature, top_k_filter, top_p_filter, sample_next_token,
    apply_repetition_penalty, block_repeated_ngrams,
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


def test_repetition_penalty_lowers_score_of_seen_positive_logit():
    logits = torch.tensor([[1.0, 5.0, 2.0]])
    penalized = apply_repetition_penalty(logits, generated_ids=[1], penalty=2.0)
    assert penalized[0, 1].item() == 2.5  # 5.0 / 2.0
    assert penalized[0, 0].item() == 1.0  # untouched
    assert penalized[0, 2].item() == 2.0  # untouched


def test_repetition_penalty_preserves_sign_of_negative_logit():
    logits = torch.tensor([[-4.0, 1.0]])
    penalized = apply_repetition_penalty(logits, generated_ids=[0], penalty=2.0)
    # A negative logit must get MORE negative (multiplied, not divided) or
    # penalizing a disliked-but-repeated token would perversely make it
    # more attractive.
    assert penalized[0, 0].item() == -8.0


def test_repetition_penalty_noop_when_disabled_or_no_history():
    logits = torch.tensor([[1.0, 5.0, 2.0]])
    assert torch.equal(apply_repetition_penalty(logits, [1], penalty=1.0), logits)
    assert torch.equal(apply_repetition_penalty(logits, [], penalty=2.0), logits)


def test_block_repeated_ngrams_forbids_exact_repeat():
    # History "A B A" with ngram_size=2: the bigram prefix "A" was already
    # followed by "B", so "B" must now be banned as the next token.
    generated = [0, 1, 0]  # token ids: A=0, B=1
    logits = torch.tensor([[5.0, 5.0, 5.0]])  # all tied
    filtered = block_repeated_ngrams(logits, generated, ngram_size=2)
    assert filtered[0, 1].item() == float("-inf")
    assert filtered[0, 0].item() == 5.0
    assert filtered[0, 2].item() == 5.0


def test_block_repeated_ngrams_noop_when_disabled_or_short_history():
    logits = torch.tensor([[1.0, 2.0]])
    assert torch.equal(block_repeated_ngrams(logits, [0, 1], ngram_size=0), logits)
    assert torch.equal(block_repeated_ngrams(logits, [0], ngram_size=3), logits)


def test_sample_next_token_avoids_looping_with_repetition_controls():
    # A degenerate distribution that strongly favors token 0 every time --
    # exactly the shape that makes a small model loop. With repetition
    # controls engaged, the same token should not be picked indefinitely.
    # A wider vocabulary than the repetition window leaves the sampler
    # somewhere to go once token 0 is banned, unlike a 4-token vocab where
    # no_repeat_ngram_size=1 would eventually forbid every candidate.
    logits = torch.zeros(1, 20)
    logits[0, 0] = 10.0
    gen = torch.Generator().manual_seed(0)
    history: list[int] = []
    for _ in range(8):
        tok = sample_next_token(
            logits, temperature=1.0, generator=gen, generated_ids=history,
            repetition_penalty=1.5, no_repeat_ngram_size=1,
        ).item()
        history.append(tok)
    assert len(set(history)) > 1, "repetition controls should break a token-0 loop"


def test_block_repeated_ngrams_falls_back_when_all_candidates_would_be_banned():
    """Banning every remaining token would leave softmax with nothing to
    sample -- that must return the vocabulary unblocked (accepting a
    forced repeat) rather than producing an all -inf row."""
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    filtered = block_repeated_ngrams(logits, generated_ids=[0, 1, 2], ngram_size=1)
    assert torch.isfinite(filtered).any()
