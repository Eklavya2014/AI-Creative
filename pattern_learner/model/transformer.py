"""
The full decoder-only Transformer architecture (GPT-style): token +
positional embeddings feed a stack of pre-norm transformer blocks (each
self-attention -> feed-forward, both with residual connections), followed
by a final layer norm and a linear head projecting back to vocabulary
logits.

This is deliberately the same architecture family as GPT-2/GPT-3/LLaMA at
small scale -- the point of "world class" here is architectural fidelity,
not parameter count. Every named requirement from the spec lives somewhere
concrete in this file or its neighbors:
  - Transformer Architecture -> PatternLearnerTransformer (this file)
  - Self-Attention           -> model/attention.py
  - Inference                -> inference/generate.py (uses this model)
  - Sampling / Temperature   -> inference/sampling.py
  - Conceptual Blending      -> model/blending.py (steers *this* model's
                                 residual stream via the `steering` hook
                                 exposed on Block.forward)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from pattern_learner.config import ModelConfig
from pattern_learner.model.attention import KVCache, MultiHeadSelfAttention


class FeedForward(nn.Module):
    """Position-wise MLP applied identically to every token. This is where
    the model does most of its per-token "reasoning" -- attention moves
    information between positions, the feed-forward network transforms it."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """One transformer block, pre-norm style:
        x = x + Attn(LN(x))
        x = x + FFN(LN(x))
    Pre-norm (LayerNorm before the sublayer, not after) is what lets deep
    transformer stacks train stably without a learning-rate warmup miracle;
    it's the choice GPT-2 onward converged on.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: KVCache | None = None,
        steering_vector: torch.Tensor | None = None,
        store_attn: bool = False,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), kv_cache=kv_cache, store_attn=store_attn)
        x = x + self.ffn(self.ln2(x))
        if steering_vector is not None:
            # Conceptual blending hook: add a concept-difference vector to
            # every position's residual stream at this layer. This is the
            # "activation steering" technique -- it nudges the model's
            # internal representation toward a blended concept without any
            # retraining, additional prompt text, or explicit instruction.
            x = x + steering_vector
        return x


class PatternLearnerTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            # Tying the input embedding and output projection is standard
            # practice since Press & Wolf (2017): it halves the largest
            # parameter matrix in a small model and regularizes the
            # embedding space (a token's input and output representation
            # are forced to be the same vector).
            self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: list[KVCache] | None = None,
        position_offset: int = 0,
        steering_vectors: dict[int, torch.Tensor] | None = None,
        store_attn: bool = False,
    ) -> torch.Tensor:
        """
        input_ids: (batch, seq_len) token ids -- the *new* chunk only when
                   kv_caches is supplied during generation.
        position_offset: how many tokens have already been generated, so
                   positional embeddings continue correctly with a KV cache.
        steering_vectors: optional {layer_index: (d_model,) tensor} for
                   conceptual blending; broadcast-added at those layers.
        """
        b, t = input_ids.shape
        positions = torch.arange(position_offset, position_offset + t, device=input_ids.device)
        x = self.token_emb(input_ids) + self.pos_emb(positions).unsqueeze(0)
        x = self.drop(x)

        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            steer = steering_vectors.get(i) if steering_vectors else None
            x = block(x, kv_cache=cache, steering_vector=steer, store_attn=store_attn)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

    def new_kv_caches(self) -> list[KVCache]:
        # Sized to the context window up front: generation can never exceed
        # it, so the cache buffers are allocated exactly once per run.
        return [KVCache(initial_capacity=self.cfg.context_length) for _ in self.blocks]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
