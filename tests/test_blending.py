import torch

from pattern_learner.model.blending import slerp, lexical_blend_prompt


def test_slerp_endpoints():
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([0.0, 1.0, 0.0])
    assert torch.allclose(slerp(a, b, 0.0), a, atol=1e-5)
    assert torch.allclose(slerp(a, b, 1.0), b, atol=1e-5)


def test_slerp_midpoint_is_unit_norm_between():
    a = torch.tensor([1.0, 0.0, 0.0]) * 2.0
    b = torch.tensor([0.0, 1.0, 0.0]) * 2.0
    mid = slerp(a, b, 0.5)
    # Midpoint of two orthogonal equal-norm vectors under slerp should be
    # equidistant in angle from both, and its norm should equal theirs.
    assert torch.allclose(mid.norm(), a.norm(), atol=1e-4)
    cos_to_a = torch.dot(mid, a) / (mid.norm() * a.norm())
    cos_to_b = torch.dot(mid, b) / (mid.norm() * b.norm())
    assert torch.allclose(cos_to_a, cos_to_b, atol=1e-4)


def test_slerp_parallel_vectors_no_nan():
    a = torch.tensor([1.0, 2.0, 3.0])
    result = slerp(a, a.clone(), 0.5)
    assert torch.isfinite(result).all()
    assert torch.allclose(result, a, atol=1e-4)


def test_lexical_blend_prompt_mentions_both_domains():
    text_a = "The stock market rallied as investors bought shares and bonds."
    text_b = "The garden bloomed with roses tulips and daffodils in spring."
    prompt = lexical_blend_prompt([text_a], [text_b], top_k=3)
    assert "Domain A" in prompt and "Domain B" in prompt
    assert len(prompt) > 0
