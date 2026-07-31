"""
Inference: the process of turning a trained model + a prompt into new text.

Autoregressive generation loop: encode the prompt, run it through the model
once to "prime" the KV cache, then repeatedly (a) sample one new token from
the current logit distribution, (b) feed just that token back in (the KV
cache means we never recompute attention over the whole prefix), (c) stop
at an end-of-sequence token or a length budget.
"""
from __future__ import annotations

import torch

import pattern_learner.config as config
from pattern_learner.inference.sampling import sample_next_token
from pattern_learner.model.transformer import PatternLearnerTransformer
from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer


@torch.no_grad()
def generate(
    model: PatternLearnerTransformer,
    tokenizer: PatternTokenizer,
    prompt: str,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float | None = None,
    no_repeat_ngram_size: int | None = None,
    seed: int | None = None,
) -> str:
    # Resolved against config.SAMPLING at call time rather than bound as
    # default parameter values, so a caller can change config.SAMPLING at
    # runtime (or a test can patch it) and have it actually take effect.
    sampling_cfg = config.SAMPLING
    max_new_tokens = max_new_tokens if max_new_tokens is not None else sampling_cfg.max_new_tokens
    temperature = temperature if temperature is not None else sampling_cfg.temperature
    top_k = top_k if top_k is not None else sampling_cfg.top_k
    top_p = top_p if top_p is not None else sampling_cfg.top_p
    repetition_penalty = (
        repetition_penalty if repetition_penalty is not None else sampling_cfg.repetition_penalty
    )
    no_repeat_ngram_size = (
        no_repeat_ngram_size if no_repeat_ngram_size is not None else sampling_cfg.no_repeat_ngram_size
    )

    model.eval()
    device = next(model.parameters()).device

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    # Encode without special tokens. Training windows are slices of a flat
    # token stream, so no training position ever begins with <|bos|>; adding
    # one at inference puts the model in a state it was never trained on and
    # degrades the first tokens it produces. Continuing a prompt should look
    # exactly like continuing mid-corpus, which is what the model learned.
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not ids:
        raise ValueError("prompt is empty after tokenization")
    ids = ids[-model.cfg.context_length :]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    kv_caches = model.new_kv_caches()
    # Prime the cache with the full prompt in one forward pass.
    logits = model(input_ids, kv_caches=kv_caches, position_offset=0)
    position = input_ids.size(1)

    generated: list[int] = []
    next_logits = logits[:, -1, :]

    for _ in range(max_new_tokens):
        next_token = sample_next_token(next_logits, temperature=temperature, top_k=top_k,
                                        top_p=top_p, generator=generator,
                                        generated_ids=generated,
                                        repetition_penalty=repetition_penalty,
                                        no_repeat_ngram_size=no_repeat_ngram_size)
        token_id = next_token.item()
        if token_id == tokenizer.eos_id:
            break
        generated.append(token_id)

        if position >= model.cfg.context_length:
            # The learned positional embedding table has exactly
            # context_length rows, so position_offset must never index past
            # it. Rather than stopping generation early, slide the window:
            # re-prime a fresh KV cache from the most recent tokens so
            # generation can continue indefinitely. Quality degrades at the
            # seam (the model loses history beyond the window) but that is
            # far better than truncating the response mid-sentence.
            recent = (ids + generated)[-(model.cfg.context_length // 2):]
            kv_caches = model.new_kv_caches()
            primer = torch.tensor([recent], dtype=torch.long, device=device)
            logits = model(primer, kv_caches=kv_caches, position_offset=0)
            position = len(recent)
            next_logits = logits[:, -1, :]
            continue

        logits = model(next_token, kv_caches=kv_caches, position_offset=position)
        next_logits = logits[:, -1, :]
        position += 1

    return tokenizer.decode(generated)
