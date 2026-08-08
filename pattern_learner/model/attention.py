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
    computed, and it's appended to the cached K/V.

    The obvious implementation is `torch.cat([cache, new], dim=2)` on every
    step, but that reallocates and copies the entire cache once per token,
    making generation O(n^2) in memory traffic on top of attention's
    unavoidable O(n^2) compute. Instead this keeps a buffer with spare
    capacity and doubles it when full, so appends are amortised O(1) and a
    200-token generation does ~8 reallocations instead of 200.
    """

    def __init__(self, initial_capacity: int = 64) -> None:
        self._k_buf: torch.Tensor | None = None
        self._v_buf: torch.Tensor | None = None
        self._len = 0
        self._initial_capacity = max(1, initial_capacity)

    @property
    def k(self) -> torch.Tensor | None:
        return None if self._k_buf is None else self._k_buf[:, :, : self._len]

    @property
    def v(self) -> torch.Tensor | None:
        return None if self._v_buf is None else self._v_buf[:, :, : self._len]

    def __len__(self) -> int:
        return self._len

    def _grow_to(self, needed: int, template: torch.Tensor) -> None:
        capacity = self._initial_capacity if self._k_buf is None else self._k_buf.size(2)
        while capacity < needed:
            capacity *= 2
        b, h, _, hd = template.shape
        new_k = template.new_empty((b, h, capacity, hd))
        new_v = template.new_empty((b, h, capacity, hd))
        if self._k_buf is not None and self._len:
            new_k[:, :, : self._len] = self._k_buf[:, :, : self._len]
            new_v[:, :, : self._len] = self._v_buf[:, :, : self._len]
        self._k_buf, self._v_buf = new_k, new_v

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_new = k.size(2)
        needed = self._len + t_new
        if self._k_buf is None or self._k_buf.size(2) < needed:
            self._grow_to(needed, k)
        self._k_buf[:, :, self._len : needed] = k
        self._v_buf[:, :, self._len : needed] = v
        self._len = needed
        return self._k_buf[:, :, :needed], self._v_buf[:, :, :needed]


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

        if store_attn:
            # Explicit path: computes and keeps the full attention matrix so
            # it can be inspected. Mathematically identical to the fused path
            # below, just materialising the (b,h,t_new,t_k) weights that the
            # fused kernel deliberately never writes to memory.
            out = self._attend_explicitly(q, k, v, t_new, t_k, x.device)
        else:
            # Fused scaled-dot-product attention. Same operation -- softmax(
            # QK^T / sqrt(head_dim)) V with a causal mask -- but PyTorch
            # dispatches it to a kernel that fuses the matmul, scale, mask,
            # softmax and second matmul into one pass, never materialising
            # the full attention matrix. That drops peak memory from
            # O(t^2) per head to O(t) and is several times faster at these
            # sequence lengths.
            if t_new == t_k:
                # No cache: the standard lower-triangular mask, which the
                # kernel can apply implicitly without building a mask tensor.
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    dropout_p=self.attn_dropout.p if self.training else 0.0,
                    is_causal=True,
                )
            else:
                # Generating with a KV cache: the new tokens may attend to
                # everything already cached, so the mask is offset rather
                # than triangular and has to be passed explicitly.
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=self._causal_mask(t_new, t_k, x.device, invert=True),
                    dropout_p=self.attn_dropout.p if self.training else 0.0,
                )

        out = self._merge_heads(out)
        out = self.resid_dropout(self.out_proj(out))
        return out

    def _causal_mask(self, t_new: int, t_k: int, device, invert: bool = False) -> torch.Tensor:
        """Position i of the new chunk may attend to all cached positions plus
        new positions <= i. With no cache, t_k == t_new and this is the
        standard lower-triangular mask.

        `invert=False` returns True where attention is *forbidden* (for
        masked_fill); `invert=True` returns True where it is *allowed*, which
        is the convention scaled_dot_product_attention's boolean mask uses.
        """
        offset = t_k - t_new
        q_idx = torch.arange(t_new, device=device).unsqueeze(1) + offset  # (t_new,1)
        k_idx = torch.arange(t_k, device=device).unsqueeze(0)             # (1,t_k)
        return k_idx <= q_idx if invert else k_idx > q_idx

    def _attend_explicitly(self, q, k, v, t_new: int, t_k: int, device) -> torch.Tensor:
        # Scaled dot-product attention scores: Query . Key^T / sqrt(head_dim).
        # The sqrt(head_dim) scaling keeps the dot-product magnitude roughly
        # independent of head_dim, which otherwise pushes softmax into a
        # near-one-hot regime and starves gradients.
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (b,h,t_new,t_k)
        scores = scores.masked_fill(self._causal_mask(t_new, t_k, device), float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        self.last_attn_weights = attn_weights.detach()

        return torch.matmul(attn_weights, v)  # (b,h,t_new,hd) -- weighted sum of Values
