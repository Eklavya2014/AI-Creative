"""
Inference: the process of turning a trained model + a prompt into new text.

Autoregressive generation loop: encode the prompt, run it through the model
once to "prime" the KV cache, then repeatedly (a) sample one new token from
the current logit distribution, (b) feed just that token back in (the KV
cache means we never recompute attention over the whole prefix), (c) stop
at an end-of-sequence token or a length budget.
"""
from __future__ import annotations

from typing import Iterable

import torch

import pattern_learner.config as config
from pattern_learner.inference.sampling import sample_next_token
from pattern_learner.model.transformer import PatternLearnerTransformer
from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer


# inference_mode rather than no_grad: it additionally skips autograd's
# version-counter bookkeeping on every tensor produced, which is pure
# overhead in a loop that runs one forward pass per generated token.
@torch.inference_mode()
def generate(
    model: PatternLearnerTransformer,
    tokenizer: PatternTokenizer,
    prompt: str,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int | None = None,
    stop_ids: Iterable[int] | None = None,
) -> str:
    # Resolved against config.SAMPLING at call time rather than bound as
    # default parameter values, so a caller can change config.SAMPLING at
    # runtime (or a test can patch it) and have it actually take effect.
    sampling_cfg = config.SAMPLING
    max_new_tokens = max_new_tokens if max_new_tokens is not None else sampling_cfg.max_new_tokens
    temperature = temperature if temperature is not None else sampling_cfg.temperature
    top_k = top_k if top_k is not None else sampling_cfg.top_k
    top_p = top_p if top_p is not None else sampling_cfg.top_p

    model.eval()
    device = next(model.parameters()).device

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    ids = tokenizer.encode(prompt, add_special_tokens=True)[:-1]  # drop trailing eos, we're continuing
    ids = ids[-model.cfg.context_length :]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    kv_caches = model.new_kv_caches()
    # Prime the cache with the full prompt in one forward pass.
    logits = model(input_ids, kv_caches=kv_caches, position_offset=0)
    position = input_ids.size(1)

    generated: list[int] = []
    next_logits = logits[:, -1, :]

    # Any of these ends generation. `eos` always does; a caller answering a
    # question also passes the dialogue role tokens, so a reply stops at its
    # own turn boundary instead of running on into an invented next question.
    stops = {tokenizer.eos_id}
    if stop_ids:
        stops.update(i for i in stop_ids if i is not None)

    for _ in range(max_new_tokens):
        next_token = sample_next_token(next_logits, temperature=temperature, top_k=top_k,
                                        top_p=top_p, generator=generator)
        token_id = next_token.item()
        if token_id in stops:
            break
        generated.append(token_id)

        if position >= model.cfg.context_length:
            break  # hit the model's context window; a production system would slide the window here

        logits = model(next_token, kv_caches=kv_caches, position_offset=position)
        next_logits = logits[:, -1, :]
        position += 1

    return tokenizer.decode(generated)
