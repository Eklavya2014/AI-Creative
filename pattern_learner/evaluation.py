"""
An honest check of "can this thing communicate": generates continuations
for a fixed battery of conversational prompts and scores them against
concrete, inspectable criteria -- not a vibe-based judgment.

This deliberately measures narrow, well-defined things a language model can
fail at independently of each other:
  - grammatical well-formedness (does each generated sentence parse with a
    subject-ish dependency and a finite verb, per spaCy)
  - repetition collapse (a classic small/undertrained LM failure mode:
    looping on the same n-gram instead of producing new content)
  - lexical diversity (type-token ratio -- a crude but real proxy for
    "not just regurgitating one memorized phrase")

None of these add up to "sounds human." They add up to a report card that
won't lie to you the way eyeballing one cherry-picked sample can.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CHECK_PROMPTS = [
    "Hello, how are you",
    "The sun is",
    "Water is important because",
    "Bees help plants by",
    "The history of computers shows that",
    "In the forest,",
    "Scientists study climate change to",
    "The human body digests food by",
]


@dataclass
class PromptResult:
    prompt: str
    completion: str
    n_sentences: int
    frac_with_finite_verb: float
    repetition_ratio: float  # 1.0 = no repeated trigrams, 0.0 = total collapse
    type_token_ratio: float


@dataclass
class CheckReport:
    results: list[PromptResult] = field(default_factory=list)

    def summary(self) -> dict:
        if not self.results:
            return {}
        n = len(self.results)
        return {
            "prompts_checked": n,
            "avg_frac_sentences_with_finite_verb": sum(r.frac_with_finite_verb for r in self.results) / n,
            "avg_repetition_ratio": sum(r.repetition_ratio for r in self.results) / n,
            "avg_type_token_ratio": sum(r.type_token_ratio for r in self.results) / n,
        }


def _trigram_repetition_ratio(tokens: list[str]) -> float:
    if len(tokens) < 3:
        return 1.0
    trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
    return len(set(trigrams)) / len(trigrams)


def _type_token_ratio(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    return len(set(t.lower() for t in tokens)) / len(tokens)


def score_completion(nlp, prompt: str, completion: str) -> PromptResult:
    doc = nlp(completion)
    sentences = list(doc.sents)
    n_sentences = len(sentences)

    with_verb = 0
    for sent in sentences:
        has_finite_verb = any(
            t.pos_ in ("VERB", "AUX") and t.dep_ in ("ROOT", "conj", "ccomp", "advcl")
            for t in sent
        )
        if has_finite_verb:
            with_verb += 1
    frac_with_finite_verb = (with_verb / n_sentences) if n_sentences else 0.0

    tokens = [t.text for t in doc if not t.is_space and not t.is_punct]
    repetition_ratio = _trigram_repetition_ratio(tokens)
    ttr = _type_token_ratio(tokens)

    return PromptResult(
        prompt=prompt,
        completion=completion,
        n_sentences=n_sentences,
        frac_with_finite_verb=frac_with_finite_verb,
        repetition_ratio=repetition_ratio,
        type_token_ratio=ttr,
    )


def run_check(model, tokenizer, max_new_tokens: int = 40, temperature: float = 0.7,
              top_k: int = 40, top_p: float = 0.9, seed: int = 42) -> CheckReport:
    # Reuse the process-wide pipeline rather than loading a second copy,
    # and inherit its actionable error message when the model is missing.
    from pattern_learner.grammar.extractor import get_nlp
    from pattern_learner.inference.generate import generate

    nlp = get_nlp()
    report = CheckReport()

    for i, prompt in enumerate(CHECK_PROMPTS):
        completion = generate(
            model, tokenizer, prompt,
            max_new_tokens=max_new_tokens, temperature=temperature,
            top_k=top_k, top_p=top_p, seed=seed + i,
        )
        report.results.append(score_completion(nlp, prompt, completion))

    return report


def print_report(report: CheckReport) -> None:
    print("=" * 70)
    print("PATTERN LEARNER -- COMMUNICATION CHECK (heuristic, not a human judgment)")
    print("=" * 70)
    for r in report.results:
        print(f"\nPrompt: {r.prompt!r}")
        print(f"Completion: {r.completion!r}")
        print(f"  sentences={r.n_sentences}  "
              f"finite-verb-sentences={r.frac_with_finite_verb:.0%}  "
              f"non-repetition={r.repetition_ratio:.0%}  "
              f"lexical-diversity={r.type_token_ratio:.0%}")

    s = report.summary()
    print("\n" + "-" * 70)
    print("AGGREGATE (averaged across all prompts):")
    for k, v in s.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

    print(
        "\nWhat this does and doesn't tell you:\n"
        "  - High finite-verb-sentence rate + high non-repetition + reasonable\n"
        "    lexical diversity means the model produces grammatically structured,\n"
        "    non-degenerate text -- a real, measurable capability.\n"
        "  - It does NOT mean the model understands what it's saying, holds a\n"
        "    conversation, answers questions correctly, or reasons. Fluent-sounding\n"
        "    != correct or coherent-in-meaning. A model this size (millions, not\n"
        "    billions, of parameters; megabytes, not terabytes, of text) will\n"
        "    plateau well short of that regardless of how many more files you add --\n"
        "    that gap is closed by scale (parameters + compute + data), not by\n"
        "    corpus size alone."
    )
