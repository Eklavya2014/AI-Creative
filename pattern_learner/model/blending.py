"""
Conceptual blending: merging ideas from different domains to create
something novel (Fauconnier & Turner's "conceptual integration" theory,
computationally: two input mental spaces project partial structure into a
blended space that has emergent structure of its own).

This module implements it two ways, deliberately layered:

1. Sub-symbolic / activation steering (the deep-learning-native version):
   run each domain's texts through the trained transformer, pool the
   hidden state at a chosen layer into one "concept vector" per domain,
   then interpolate between two concept vectors (spherical interpolation,
   which stays on the hidden-state hypersphere rather than cutting through
   its low-density interior the way linear interpolation would). The
   resulting blended vector is injected into the model's residual stream
   during generation (see Block.forward's `steering_vector` hook in
   model/transformer.py) -- the model's own generation is steered toward
   a point "between" the two domains it has never occupied for any single
   real document.

2. Symbolic / lexical blending (the classical-cognitive-science version):
   extract each domain's most distinctive vocabulary via TF-IDF, and
   construct a blended prompt that juxtaposes both domains' characteristic
   terms. This is cheap, needs no trained model, and is easy to inspect --
   good for bootstrapping blending before the transformer has trained long
   enough for its hidden states to be meaningful.

Both are exposed; `blend` picks activation steering if a trained model is
available and falls back to the lexical method otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ConceptVector:
    label: str
    vector: torch.Tensor  # (d_model,)
    source_texts: list[str]


def slerp(a: torch.Tensor, b: torch.Tensor, alpha: float) -> torch.Tensor:
    """Spherical linear interpolation between two vectors. Used instead of
    plain linear interpolation (a*(1-alpha) + b*alpha) because in the high
    dimensional hidden-state space, most of the probability mass of
    "typical" activations sits near a hypersphere shell -- linear
    interpolation between two points on that shell cuts through the
    low-density middle and tends to produce an off-manifold (garbage)
    vector, whereas slerp travels along the shell itself."""
    a_norm = a / (a.norm() + 1e-8)
    b_norm = b / (b.norm() + 1e-8)
    dot = torch.clamp((a_norm * b_norm).sum(), -1.0, 1.0)
    omega = torch.acos(dot)
    if omega.abs() < 1e-6:
        return a * (1 - alpha) + b * alpha  # nearly parallel -- lerp is fine and avoids div-by-0
    sin_omega = torch.sin(omega)
    coeff_a = torch.sin((1 - alpha) * omega) / sin_omega
    coeff_b = torch.sin(alpha * omega) / sin_omega
    # Blend direction via slerp, blend magnitude via plain lerp so the
    # result's norm sits sensibly between the two inputs' norms.
    mag = (1 - alpha) * a.norm() + alpha * b.norm()
    direction = coeff_a * a_norm + coeff_b * b_norm
    return direction * mag


@torch.no_grad()
def extract_concept_vector(model, tokenizer, texts: list[str], layer: int, label: str) -> ConceptVector:
    """Mean-pools the residual-stream activation at `layer` across all
    tokens of all given texts into one vector representing "what this
    domain typically looks like" to the model."""
    device = next(model.parameters()).device
    model.eval()

    accum = torch.zeros(model.cfg.d_model, device=device)
    total_tokens = 0

    # We tap the block's output by running the forward pass layer-by-layer
    # ourselves (cheap: no kv cache bookkeeping needed for a one-shot pool).
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=True)[: model.cfg.context_length]
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        x = model.token_emb(input_ids) + model.pos_emb(
            torch.arange(len(ids), device=device)
        ).unsqueeze(0)
        for i, block in enumerate(model.blocks):
            x = block(x)
            if i == layer:
                accum += x.sum(dim=1).squeeze(0)
                total_tokens += x.size(1)
                break

    vector = accum / max(1, total_tokens)
    return ConceptVector(label=label, vector=vector, source_texts=texts)


def blend_activation_vectors(a: ConceptVector, b: ConceptVector, alpha: float = 0.5) -> torch.Tensor:
    """The blended concept vector itself (before deciding which layers to
    inject it at)."""
    return slerp(a.vector, b.vector, alpha)


def make_steering_vectors(blended: torch.Tensor, layers: list[int], strength: float = 1.0
                           ) -> dict[int, torch.Tensor]:
    """Builds the {layer: vector} dict that PatternLearnerTransformer.forward
    expects, applying the same blended vector at each requested layer,
    scaled by `strength` (a simple knob for how hard to push generation
    toward the blend -- 0 disables it, 1.0 is the raw blended vector,
    >1 exaggerates it)."""
    return {layer: blended * strength for layer in layers}


# --- Lexical / symbolic fallback -------------------------------------------

def lexical_blend_prompt(domain_a_texts: list[str], domain_b_texts: list[str],
                          top_k: int = 8) -> str:
    """Builds a blended prompt by combining each domain's most distinctive
    terms (TF-IDF against the union of both domains as the background
    corpus), so the model is nudged toward both domains lexically even
    with no trained hidden states to steer."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = [" ".join(domain_a_texts), " ".join(domain_b_texts)]
    vectorizer = TfidfVectorizer(max_features=2000, stop_words="english")
    tfidf = vectorizer.fit_transform(docs)
    terms = vectorizer.get_feature_names_out()

    def top_terms(row_idx: int) -> list[str]:
        row = tfidf[row_idx].toarray().ravel()
        top_idx = row.argsort()[::-1][:top_k]
        return [terms[i] for i in top_idx if row[i] > 0]

    a_terms = top_terms(0)
    b_terms = top_terms(1)
    return (
        f"Combine ideas from these two domains into one novel concept.\n"
        f"Domain A key concepts: {', '.join(a_terms)}\n"
        f"Domain B key concepts: {', '.join(b_terms)}\n"
        f"Blended idea:"
    )
