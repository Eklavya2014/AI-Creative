"""
Sampling strategies for turning a next-token logit distribution into an
actual chosen token.

Greedy decoding (always argmax) is deterministic and repetitive -- it makes
transformers sound like a broken record ("the the the..." under
degenerate conditions, or safe/bland text otherwise). Sampling instead
draws from the probability distribution, optionally reshaped first, so the
same prompt can produce different, more human-like continuations.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Temperature rescales the logits before softmax: dividing by T < 1
    sharpens the distribution (more confident / conservative / deterministic
    in the limit T->0, equivalent to greedy), dividing by T > 1 flattens it
    (more diverse / creative / random in the limit T->inf, equivalent to
    uniform sampling). T == 1.0 leaves the model's raw distribution alone.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0 (use a very small value, not 0, for near-greedy)")
    return logits / temperature


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Zero out (via -inf) every logit outside the top-k, so sampling can
    only ever choose among the k most likely tokens. Guards against the
    long, near-zero-probability tail of the vocabulary ever being picked
    just because there are thousands of unlikely tokens splitting very
    little probability mass among them."""
    if k <= 0 or k >= logits.size(-1):
        return logits
    top_values, _ = torch.topk(logits, k, dim=-1)
    threshold = top_values[..., -1, None]
    return logits.masked_fill(logits < threshold, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus sampling (Holtzman et al., 2019): keep the smallest set of
    top tokens whose cumulative probability just exceeds p, discard the
    rest. Unlike top-k, this adapts the candidate set size to how peaked
    or flat the distribution actually is at each step -- a confident
    distribution keeps very few tokens, an uncertain one keeps many."""
    if p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(sorted_probs, dim=-1)

    # Shift right by one so we always keep at least the top token, and keep
    # the first token that *crosses* p, not the last one strictly under it.
    sorted_mask = cumulative - sorted_probs > p
    sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))

    # Scatter back to original vocabulary order.
    out = torch.full_like(logits, float("-inf"))
    out.scatter_(-1, sorted_idx, sorted_logits)
    return out


def apply_repetition_penalty(
    logits: torch.Tensor, generated_ids: list[int], penalty: float
) -> torch.Tensor:
    """Discourage tokens the model has already produced in this generation
    (Keskar et al., 2019 / CTRL).

    Small, under-trained language models degenerate into loops ("the the
    the...", or longer repeated phrases) far more readily than large ones
    -- sampling alone (temperature/top-k/top-p) does nothing to prevent
    this, since a token stuck in a loop can still be the single most
    probable next token at every step. The penalty divides the logit of
    every already-seen token by `penalty` when its score is positive, and
    multiplies (rather than divides) when negative, so the direction of a
    negative logit is preserved instead of accidentally being flipped into
    a more attractive one.
    """
    if penalty == 1.0 or not generated_ids:
        return logits
    logits = logits.clone()
    seen = torch.tensor(sorted(set(generated_ids)), device=logits.device, dtype=torch.long)
    scores = logits.index_select(-1, seen)
    scores = torch.where(scores > 0, scores / penalty, scores * penalty)
    logits.index_copy_(-1, seen, scores)
    return logits


def block_repeated_ngrams(
    logits: torch.Tensor, generated_ids: list[int], ngram_size: int
) -> torch.Tensor:
    """Forbid any token that would complete an n-gram already seen in this
    generation (the `no_repeat_ngram_size` technique used across most
    generation libraries). Stronger and more surgical than the repetition
    penalty: it targets exact repeated phrases rather than discouraging
    individual tokens everywhere, so it doesn't punish a token for
    legitimately recurring (e.g. "the") outside of a repeated phrase.
    """
    if ngram_size <= 0 or len(generated_ids) < ngram_size - 1:
        return logits
    prefix = tuple(generated_ids[-(ngram_size - 1):]) if ngram_size > 1 else ()
    banned = set()
    for i in range(len(generated_ids) - ngram_size + 1):
        if tuple(generated_ids[i : i + ngram_size - 1]) == prefix:
            banned.add(generated_ids[i + ngram_size - 1])
    if not banned or len(banned) >= logits.size(-1):
        # Banning every remaining candidate (plausible with ngram_size=1 on
        # a tiny vocabulary, or a very short generation) would leave
        # softmax nothing to sample from. Forcing a repeat is strictly
        # better than crashing the whole generation.
        return logits
    logits = logits.clone()
    idx = torch.tensor(sorted(banned), device=logits.device, dtype=torch.long)
    logits.index_fill_(-1, idx, float("-inf"))
    return logits


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
    generated_ids: list[int] | None = None,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
) -> torch.Tensor:
    """
    logits: (batch, vocab_size) raw scores for the next token.
    Returns: (batch, 1) sampled token ids.

    Order matters: repetition controls act on the raw logits (they need
    the model's actual confidence to judge, before it's reshaped), then
    temperature reshapes the whole distribution, then top-k prunes to a
    fixed candidate count, then top-p further prunes by cumulative mass,
    and only then do we normalize and draw a sample.

    generated_ids is only meaningful for batch size 1 -- the callers in
    this project (autoregressive single-sequence generation) never batch
    multiple independent sequences through one call, so a single shared
    history is correct here.
    """
    if generated_ids and repetition_penalty != 1.0:
        logits = apply_repetition_penalty(logits, generated_ids, repetition_penalty)
    if generated_ids and no_repeat_ngram_size > 0:
        logits = block_repeated_ngrams(logits, generated_ids, no_repeat_ngram_size)

    logits = apply_temperature(logits, temperature)
    if top_k > 0:
        logits = top_k_filter(logits, top_k)
    if top_p < 1.0:
        logits = top_p_filter(logits, top_p)

    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1, generator=generator)
    return next_token
