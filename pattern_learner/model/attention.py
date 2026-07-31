"""
Multi-head causal self-attention, implemented from scratch (no
nn.MultiheadAttention shortcut) so every step of "the model decides which
words matter" is visible and hackable.

The core idea: for every position in the sequence, the model builds a
Query ("what am I looking for?"), and every position (including itself)
offers a Key ("what do I contain?") and a Value ("what information will I
actually pass along if picked?"). The dot product of a Query with all Keys
produces a relevance score per position -- softmax turns those scores into
a probability distribution ("attention weights"), and the output is the
weighted sum of Values under that distribution. That's the whole
mechanism: it's a soft, differentiable lookup table the model learns to
address.

"Causal" means position i is only allowed to attend to positions <= i --
enforced with an additive -inf mask before the softmax -- so the model
can never peek at future tokens during training or generation.

"Multi-head" runs several independent copies of this lookup in parallel
subspaces (each of dimension d_model / n_heads), which lets different heads
specialize (one might track syntax, another long-range coreference,
another local n-gram statistics) and then concatenates their outputs.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class KVCache:
    """Holds past key/value tensors for one attention layer during
    autoregressive generation, so we don't recompute attention over the
    entire prefix at every new token -- only the newest token's Q/K/V is
    computed, and it's concatenated onto the cached K/V."""

    def __init__(self) -> None:
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k is None:
            self.k, self.v = k, v
        else:
            self.k = torch.cat([self.k, k], dim=2)
            self.v = torch.cat([self.v, v], dim=2)
        return self.k, self.v


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_model = d_model

        # Combined projections for efficiency; split into heads afterwards.
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Populated by the last forward() call so callers (e.g. an
        # interpretability/inspection tool) can look at what the model
        # attended to. Shape: (batch, n_heads, seq_q, seq_k).
        self.last_attn_weights: torch.Tensor | None = None

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)  # (b, h, t, hd)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, h, t, hd = x.shape
        return x.transpose(1, 2).contiguous().view(b, t, h * hd)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: KVCache | None = None,
        store_attn: bool = False,
    ) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model) -- only the *new* tokens when kv_cache
           is in use during generation; the full sequence during training.
        """
        b, t_new, _ = x.shape

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        if kv_cache is not None:
            k, v = kv_cache.update(k, v)

        t_k = k.size(2)

        # Use PyTorch's fused scaled-dot-product kernel in the normal
        # training path.  Besides avoiding several large intermediate Python
        # operations, it lets PyTorch select its best CPU/CUDA implementation.
        # We deliberately retain the explicit path for inspection and cached
        # generation, where callers need the attention matrix or the causal
        # diagonal is offset by the existing KV cache.
        if kv_cache is None and not store_attn:
            dropout_p = self.attn_dropout.p if self.training else 0.0
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=True,
            )
            out = self._merge_heads(out)
            return self.resid_dropout(self.out_proj(out))

        # Scaled dot-product attention scores: Query . Key^T / sqrt(head_dim).
        # The sqrt(head_dim) scaling keeps the dot-product magnitude roughly
        # independent of head_dim, which otherwise pushes softmax into a
        # near-one-hot regime and starves gradients.
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (b,h,t_new,t_k)

        # Causal mask: position i (in the new chunk) may attend to all cached
        # positions plus new positions <= i. When kv_cache is None, t_k == t_new
        # and this is the standard lower-triangular mask.
        offset = t_k - t_new
        q_idx = torch.arange(t_new, device=x.device).unsqueeze(1) + offset  # (t_new,1)
        k_idx = torch.arange(t_k, device=x.device).unsqueeze(0)             # (1,t_k)
        causal_mask = k_idx > q_idx  # True where future -> must be masked
        scores = scores.masked_fill(causal_mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        if store_attn:
            self.last_attn_weights = attn_weights.detach()

        out = torch.matmul(attn_weights, v)  # (b,h,t_new,hd) -- weighted sum of Values
        out = self._merge_heads(out)
        out = self.resid_dropout(self.out_proj(out))
        return out
