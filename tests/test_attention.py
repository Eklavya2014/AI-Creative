import torch

from pattern_learner.model.attention import MultiHeadSelfAttention, KVCache


def test_output_shape():
    attn = MultiHeadSelfAttention(d_model=32, n_heads=4)
    x = torch.randn(2, 5, 32)
    out = attn(x)
    assert out.shape == (2, 5, 32)


def test_causal_mask_blocks_future():
    attn = MultiHeadSelfAttention(d_model=16, n_heads=2, dropout=0.0)
    attn.eval()
    x = torch.randn(1, 4, 16)
    attn(x, store_attn=True)
    weights = attn.last_attn_weights  # (1, heads, t, t)
    # For every query position i, attention weight to any key position j > i must be ~0.
    for i in range(4):
        for j in range(i + 1, 4):
            assert torch.allclose(weights[0, :, i, j], torch.zeros_like(weights[0, :, i, j]), atol=1e-6)


def test_attention_rows_sum_to_one():
    attn = MultiHeadSelfAttention(d_model=16, n_heads=2, dropout=0.0)
    attn.eval()
    x = torch.randn(1, 4, 16)
    attn(x, store_attn=True)
    row_sums = attn.last_attn_weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(d_model=16, n_heads=2, dropout=0.0)
    attn.eval()
    x = torch.randn(1, 5, 16)

    with torch.no_grad():
        full_out = attn(x)

        cache = KVCache()
        outs = []
        for t in range(5):
            outs.append(attn(x[:, t : t + 1, :], kv_cache=cache))
        incremental_out = torch.cat(outs, dim=1)

    assert torch.allclose(full_out, incremental_out, atol=1e-5)
