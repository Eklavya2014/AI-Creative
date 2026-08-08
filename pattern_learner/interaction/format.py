"""
The dialogue file format: how the system is taught to *interact* rather
than merely to continue prose.

Everything else this project ingests is flat text, from which the model
learns what English looks like. That is necessary but not sufficient: a
model trained only on encyclopaedia articles continues encyclopaedia
articles. It has never seen a turn end, so it has no notion of "the user
asked something and now it is my turn to answer, and then stop."

A `.dlg` file supplies exactly that structure:

    <CONTEXT> The user is asking about everyday science.
    <ASK> How do I boil water?
    <THINK> The user wants a simple, practical answer.
    <ACTION> set_heat(temperature=100)
    <RESULT> The stove is set to 100 degrees.
    <RESPONSE> Heat the water to 100 degrees Celsius. Then it boils.
    <END>

Seven tags, each owning the rest of its line plus any following untagged
lines (so bodies can run to several lines without ceremony):

    <CONTEXT>   optional scene-setting, before a conversation's first ASK
    <ASK>       what the user wants
    <THINK>     private reasoning, not shown to the user
    <ACTION>    something the system does, written as a call
    <RESULT>    what that action produced
    <RESPONSE>  what the system says back
    <END>       closes a conversation; EOF closes an open one implicitly

Why validation is strict
------------------------
This data teaches behaviour, so a malformed file teaches malformed
behaviour -- silently. An `<ASK>` with no `<RESPONSE>` teaches the model
that questions sometimes go unanswered; an `<ACTION>` in place of a reply
teaches it to act and then say nothing. Those are exactly the habits you
cannot debug later by looking at weights. So the grammar below is enforced
as an explicit state machine and violations name the offending line.

Why it is fast
--------------
One pass, no regular expressions: a line is a tag line only if it starts
with "<", and the tag is then a single dict lookup on the slice up to ">".
Bodies accumulate in a list and are joined once per turn, so a long body
costs one allocation rather than one per line. Conversations are yielded
from a generator, so peak memory is one conversation, not one file --
a directory of dialogue files streams through in constant space.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator

# --- tags -------------------------------------------------------------------

CONTEXT = "CONTEXT"
ASK = "ASK"
THINK = "THINK"
ACTION = "ACTION"
RESULT = "RESULT"
RESPONSE = "RESPONSE"
END = "END"

#: Every tag that may open a line, in the order they typically appear.
TAGS: tuple[str, ...] = (CONTEXT, ASK, THINK, ACTION, RESULT, RESPONSE, END)

#: Roles that carry a body. `END` is punctuation, not content.
CONTENT_TAGS: frozenset[str] = frozenset({CONTEXT, ASK, THINK, ACTION, RESULT, RESPONSE})

_TAG_SET = frozenset(TAGS)

#: Special tokens written into the training corpus, one per content role.
#: These are registered with the tokenizer (see tokenizer/train_tokenizer.py)
#: so BPE treats each as a single atomic unit. Without that they would be
#: split into subword fragments and the turn structure would be invisible
#: to the model -- the whole point of the format would be lost.
ROLE_TOKENS: dict[str, str] = {
    CONTEXT: "<|context|>",
    ASK: "<|ask|>",
    THINK: "<|think|>",
    ACTION: "<|action|>",
    RESULT: "<|result|>",
    RESPONSE: "<|response|>",
}

#: Marks the end of one exchange. The model learns to emit this, which is
#: what lets generation stop at the end of a reply instead of rambling on.
END_TURN_TOKEN = "<|endturn|>"

#: Everything the tokenizer must treat atomically, in a stable order.
SPECIAL_TOKENS: tuple[str, ...] = tuple(ROLE_TOKENS[t] for t in TAGS if t in ROLE_TOKENS) + (
    END_TURN_TOKEN,
)


class DialogueError(ValueError):
    """A dialogue file that would teach the model something malformed."""

    def __init__(self, line_no: int, message: str, source: str = "") -> None:
        self.line_no = line_no
        self.source = source
        where = f"{source}:{line_no}" if source else f"line {line_no}"
        super().__init__(f"{where}: {message}")


@dataclass
class Turn:
    role: str
    text: str
    line_no: int


@dataclass
class Conversation:
    turns: list[Turn] = field(default_factory=list)
    context: str | None = None
    line_no: int = 0

    def roles(self) -> list[str]:
        return [t.role for t in self.turns]

    def exchanges(self) -> list[tuple[str, str]]:
        """(ask, response) pairs -- the supervision signal in its simplest form."""
        pairs: list[tuple[str, str]] = []
        pending: str | None = None
        for turn in self.turns:
            if turn.role == ASK:
                pending = turn.text
            elif turn.role == RESPONSE and pending is not None:
                pairs.append((pending, turn.text))
                pending = None
        return pairs

    def actions(self) -> list[str]:
        return [t.text for t in self.turns if t.role == ACTION]


# --- the grammar ------------------------------------------------------------
#
# Which tags may legally follow which. `None` is the start of a conversation.
# Encoding this as a table rather than a pile of if-statements keeps the rule
# set readable and makes it obvious what is and isn't allowed.
_ALLOWED_NEXT: dict[str | None, frozenset[str]] = {
    None:      frozenset({CONTEXT, ASK}),
    CONTEXT:   frozenset({ASK}),
    ASK:       frozenset({THINK, ACTION, RESPONSE}),
    THINK:     frozenset({THINK, ACTION, RESPONSE}),
    ACTION:    frozenset({RESULT, ACTION, RESPONSE}),
    RESULT:    frozenset({ACTION, THINK, RESPONSE}),
    RESPONSE:  frozenset({ASK, END}),
}

_DESCRIPTIONS = {
    CONTEXT: "<CONTEXT> may only appear before a conversation's first <ASK>",
    ASK: "<ASK> may only start a conversation or follow a <RESPONSE>",
    THINK: "<THINK> must follow an <ASK>, a <RESULT>, or another <THINK>",
    ACTION: "<ACTION> must follow an <ASK>, <THINK>, <RESULT>, or another <ACTION>",
    RESULT: "<RESULT> must follow an <ACTION>",
    RESPONSE: "<RESPONSE> must follow an <ASK>, <THINK>, <ACTION>, or <RESULT>",
    END: "<END> must follow a <RESPONSE>",
}


def _split_tag(line: str) -> tuple[str, str] | None:
    """Return (TAG, rest) if this line opens a tag, else None.

    Deliberately not a regex: this runs on every line of every dialogue
    file, and `startswith` + one `index` + a set lookup is markedly cheaper
    than even a compiled pattern's match machinery.
    """
    if not line.startswith("<"):
        return None
    close = line.find(">")
    if close == -1:
        return None
    tag = line[1:close]
    if tag not in _TAG_SET:
        return None
    return tag, line[close + 1:].strip()


def parse_dialogue(text: str, source: str = "") -> Iterator[Conversation]:
    """Yield each `Conversation` in a dialogue file.

    Raises `DialogueError` (carrying the line number) on anything that
    violates the grammar above.
    """
    conversation = Conversation()
    prev_role: str | None = None

    # The turn currently being accumulated: its role, its body lines, and
    # the line it started on.
    cur_role: str | None = None
    cur_body: list[str] = []
    cur_line = 0
    saw_any_tag = False

    def flush() -> None:
        nonlocal cur_role, cur_body
        if cur_role is None:
            return
        body = "\n".join(cur_body).strip()
        if cur_role == CONTEXT:
            conversation.context = body
        else:
            conversation.turns.append(Turn(role=cur_role, text=body, line_no=cur_line))
        cur_role, cur_body = None, []

    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        parsed = _split_tag(line)

        if parsed is None:
            if not line:
                # Blank lines separate paragraphs inside a body, and are
                # ignored entirely between turns.
                if cur_role is not None:
                    cur_body.append("")
                continue
            if cur_role is None:
                raise DialogueError(
                    line_no,
                    f"text outside any tag: {line[:60]!r}. Every line must belong to a "
                    f"tag such as <ASK> or <RESPONSE>.",
                    source,
                )
            cur_body.append(line)          # continuation of the current body
            continue

        tag, rest = parsed
        saw_any_tag = True

        allowed = _ALLOWED_NEXT[prev_role]
        if tag not in allowed:
            after = f"after <{prev_role}>" if prev_role else "at the start of a conversation"
            raise DialogueError(
                line_no, f"<{tag}> is not allowed {after}. {_DESCRIPTIONS[tag]}.", source
            )

        flush()

        if tag == END:
            if not conversation.turns:
                raise DialogueError(line_no, "<END> closes an empty conversation", source)
            yield conversation
            conversation = Conversation(line_no=line_no + 1)
            prev_role = None
            continue

        if tag == ASK and prev_role == RESPONSE:
            pass  # multi-turn continuation within the same conversation

        cur_role, cur_body, cur_line = tag, ([rest] if rest else []), line_no
        prev_role = tag

    flush()

    if prev_role is not None:
        # EOF with a conversation still open. It must still be well-formed:
        # a trailing <ASK> with no <RESPONSE> is precisely the "questions go
        # unanswered" pattern we refuse to teach.
        if prev_role != RESPONSE:
            raise DialogueError(
                len(text.splitlines()),
                f"file ends after <{prev_role}>; a conversation must end with a "
                f"<RESPONSE> (optionally followed by <END>)",
                source,
            )
        if conversation.turns:
            yield conversation
    elif not saw_any_tag and text.strip():
        raise DialogueError(1, "no dialogue tags found in file", source)


def parse_file(path, source: str | None = None) -> list[Conversation]:
    from pathlib import Path

    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    return list(parse_dialogue(text, source=source or path.name))


# --- serialization ----------------------------------------------------------

def serialize_for_training(conversation: Conversation) -> str:
    """Render a conversation as the token stream the model trains on.

    Roles become their special tokens, and the whole exchange is terminated
    with END_TURN_TOKEN. Because these are registered special tokens, the
    model sees one symbol per role boundary -- so "a reply has ended" is a
    single thing it can learn to predict, which is what `cli respond` relies
    on to know when to stop.
    """
    parts: list[str] = []
    if conversation.context:
        parts.append(f"{ROLE_TOKENS[CONTEXT]} {conversation.context}")
    for turn in conversation.turns:
        parts.append(f"{ROLE_TOKENS[turn.role]} {turn.text}")
    parts.append(END_TURN_TOKEN)
    return "\n".join(parts)


def serialize_all(conversations: Iterable[Conversation]) -> str:
    return "\n\n".join(serialize_for_training(c) for c in conversations)


def validate_text(text: str, source: str = "") -> list[Conversation]:
    """Parse strictly and return the conversations, for linting."""
    return list(parse_dialogue(text, source=source))
