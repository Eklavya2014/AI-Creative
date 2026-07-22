import torch

from pattern_learner.config import ModelConfig
from pattern_learner.model.transformer import PatternLearnerTransformer


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(vocab_size=50, context_length=16, d_model=32, n_layers=2, n_heads=4, d_ff=64)


def test_forward_shape():
    cfg = _tiny_cfg()
    model = PatternLearnerTransformer(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    logits = model(ids)
    assert logits.shape == (2, 10, cfg.vocab_size)


def test_weight_tying():
    cfg = _tiny_cfg()
    model = PatternLearnerTransformer(cfg)
    assert model.lm_head.weight.data_ptr() == model.token_emb.weight.data_ptr()


def test_kv_cache_generation_matches_full_forward():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = PatternLearnerTransformer(cfg)
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 8))

    with torch.no_grad():
        full_logits = model(ids)

        caches = model.new_kv_caches()
        outs = []
        for t in range(8):
            logits = model(ids[:, t : t + 1], kv_caches=caches, position_offset=t)
            outs.append(logits)
        incremental_logits = torch.cat(outs, dim=1)

    assert torch.allclose(full_logits, incremental_logits, atol=1e-4)


def test_steering_vector_changes_output():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = PatternLearnerTransformer(cfg)
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 6))

    with torch.no_grad():
        base = model(ids)
        steered = model(ids, steering_vectors={0: torch.ones(cfg.d_model) * 10})

    assert not torch.allclose(base, steered)


def test_num_parameters_positive():
    model = PatternLearnerTransformer(_tiny_cfg())
    assert model.num_parameters() > 0
