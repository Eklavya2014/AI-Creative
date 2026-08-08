"""
Answering a question, as opposed to continuing a passage.

`generate` continues whatever text it is given. That is the right primitive
for prose, but it is not answering: given "How do I boil water?" a
continuation model will happily produce a second question, because in an
encyclopaedia corpus that is a plausible next sentence.

What makes answering possible is the framing the dialogue files taught:

    <|ask|> How do I boil water? \n <|response|>

Ending the prompt with the response token puts the model exactly where
every training exchange had it -- immediately after a question, at the
point where a reply begins. Generation then stops at the first structural
token, so the reply ends at its own turn boundary rather than rolling on
into an invented follow-up.

This only works if the tokenizer knows the role tokens, which means it must
have been trained after the first dialogue file was ingested. When it
wasn't, we say so plainly rather than silently returning a plain
continuation dressed up as an answer.
"""
from __future__ import annotations

from pattern_learner.interaction.format import (
    ASK,
    CONTEXT,
    END_TURN_TOKEN,
    RESPONSE,
    ROLE_TOKENS,
)


class DialogueUnsupported(RuntimeError):
    """The tokenizer predates the dialogue format."""


def build_prompt(question: str, context: str | None = None) -> str:
    """Frame a question the way training data framed it."""
    parts: list[str] = []
    if context:
        parts.append(f"{ROLE_TOKENS[CONTEXT]} {context}")
    parts.append(f"{ROLE_TOKENS[ASK]} {question.strip()}")
    parts.append(ROLE_TOKENS[RESPONSE])
    return "\n".join(parts)


def stop_ids_for(tokenizer) -> list[int]:
    """Every token that should end a reply.

    All role tokens count, not just end-of-turn: if the model emits
    `<|ask|>` it has started inventing the user's next question, which is
    the end of *its* turn just as surely.
    """
    ids = [i for i in tokenizer.role_ids.values() if i is not None]
    if tokenizer.end_turn_id is not None:
        ids.append(tokenizer.end_turn_id)
    return ids


def respond(model, tokenizer, question: str, context: str | None = None,
             max_new_tokens: int = 120, temperature: float = 0.7,
             top_k: int | None = None, top_p: float | None = None,
             seed: int | None = None) -> str:
    """Answer `question` in the dialogue framing. Returns the reply text."""
    from pattern_learner.inference.generate import generate

    if not tokenizer.supports_dialogue:
        raise DialogueUnsupported(
            "this tokenizer has no dialogue role tokens -- ingest dialogue files "
            "(cli ingest) and retrain the tokenizer (cli train-tokenizer) first, "
            f"so that {ROLE_TOKENS[ASK]} and {END_TURN_TOKEN} get their own ids"
        )

    prompt = build_prompt(question, context=context)
    reply = generate(
        model, tokenizer, prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
        stop_ids=stop_ids_for(tokenizer),
    )
    return reply.strip()
