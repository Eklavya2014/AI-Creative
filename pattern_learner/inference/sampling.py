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


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    logits: (batch, vocab_size) raw scores for the next token.
    Returns: (batch, 1) sampled token ids.

    Order matters: temperature reshapes the whole distribution first, then
    top-k prunes to a fixed candidate count, then top-p further prunes by
    cumulative mass, and only then do we normalize and draw a sample.
    """
    logits = apply_temperature(logits, temperature)
    if top_k > 0:
        logits = top_k_filter(logits, top_k)
    if top_p < 1.0:
        logits = top_p_filter(logits, top_p)

    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1, generator=generator)
    return next_token
