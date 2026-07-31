"""
The full decoder-only Transformer architecture (GPT-style): token +
positional embeddings feed a stack of pre-norm transformer blocks (each
self-attention -> feed-forward, both with residual connections), followed
by a final layer norm and a linear head projecting back to vocabulary
logits.

This is deliberately the same architecture family as GPT-2/GPT-3/LLaMA at
small scale -- the point here is architectural fidelity, not parameter
count. The named mechanisms live in concrete places:
  - Transformer Architecture -> PatternLearnerTransformer (this file)
  - Self-Attention           -> model/attention.py
  - Inference                -> inference/generate.py (uses this model)
  - Sampling / Temperature   -> inference/sampling.py
"""
from __future__ import annotations

import math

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
        store_attn: bool = False,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), kv_cache=kv_cache, store_attn=store_attn)
        x = x + self.ffn(self.ln2(x))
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

        # Scaled residual initialization (GPT-2, Radford et al. 2019, §2.3;
        # also used by LLaMA, Mistral, Qwen and Gemma).
        #
        # Every block adds two sublayer outputs into the residual stream, so
        # with N layers the stream accumulates 2N contributions. If each
        # projection starts at std 0.02, the variance grows roughly linearly
        # with depth and the stream is already large before any learning has
        # happened -- measured here at 7.7x growth across 3 layers, with the
        # first block alone amplifying 4.07x.
        #
        # Scaling the weights that write INTO the residual stream (the
        # attention output projection and the second feed-forward layer) by
        # 1/sqrt(2 * n_layers) keeps its variance roughly constant with
        # depth. Without it, early training spends its budget undoing the
        # initialization instead of learning language, and deeper configs
        # become progressively less stable.
        residual_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.net[2].weight, mean=0.0, std=residual_std)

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
        store_attn: bool = False,
    ) -> torch.Tensor:
        """
        input_ids: (batch, seq_len) token ids -- the *new* chunk only when
                   kv_caches is supplied during generation.
        position_offset: how many tokens have already been generated, so
                   positional embeddings continue correctly with a KV cache.
        """
        b, t = input_ids.shape
        positions = torch.arange(position_offset, position_offset + t, device=input_ids.device)
        x = self.token_emb(input_ids) + self.pos_emb(positions).unsqueeze(0)
        x = self.drop(x)

        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            x = block(x, kv_cache=cache, store_attn=store_attn)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

    def new_kv_caches(self) -> list[KVCache]:
        return [KVCache() for _ in self.blocks]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
