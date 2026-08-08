"""
The interaction knowledge base: what the system has observed about how a
conversation is shaped.

This is the interaction-layer counterpart to grammar/store.py, and exists
for the same reason that one does. The transformer learns turn structure
implicitly, in weights nobody can read. This database records it
explicitly, so "what does it actually know about interacting?" is a query
rather than a guess:

  - `conversations` / `turns` -- the parsed dialogues themselves, kept so a
    specific exchange can be looked up and audited after ingestion.
  - `role_transitions` -- how often each role follows each other role
    (ASK->ACTION, ACTION->RESULT, ...). This is the *shape* of interaction:
    it answers "does this system usually act before it answers?" directly
    from counts.
  - `action_vocabulary` -- every distinct action name, its arity, and how
    often it was used. The set of things the system has been taught to *do*,
    which is otherwise buried in free text.

Writes follow the same discipline as the grammar store: the caller
aggregates a whole file in memory and merges once, inside a single
transaction, using ON CONFLICT ... DO UPDATE so counts accumulate across
files. Per-row commits were what made grammar ingestion 27x slower than it
needed to be, and there is no reason to repeat that here.
"""
from __future__ import annotations

import sqlite3
from collections import Counter
from contextlib import contextmanager
from typing import Iterable, Iterator

import pattern_learner.config as config
from pattern_learner.dbschema import apply_schema
from pattern_learner.interaction.format import ASK, CONTENT_TAGS, Conversation

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT NOT NULL,
    line_no     INTEGER NOT NULL,
    context     TEXT,
    n_turns     INTEGER NOT NULL,
    UNIQUE (source, line_no)
);

CREATE TABLE IF NOT EXISTS turns (
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    position        INTEGER NOT NULL,
    role            TEXT NOT NULL,
    text            TEXT NOT NULL,
    PRIMARY KEY (conversation_id, position)
);

-- How often one role follows another. 'START' and 'END' are sentinels for
-- the beginning and end of a conversation, so opening and closing moves are
-- counted the same way as everything in between.
CREATE TABLE IF NOT EXISTS role_transitions (
    from_role TEXT NOT NULL,
    to_role   TEXT NOT NULL,
    count     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (from_role, to_role)
);

CREATE TABLE IF NOT EXISTS action_vocabulary (
    name    TEXT PRIMARY KEY,
    arity   INTEGER NOT NULL DEFAULT 0,
    count   INTEGER NOT NULL DEFAULT 0,
    example TEXT
);

CREATE TABLE IF NOT EXISTS role_counts (
    role  TEXT PRIMARY KEY,
    count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS interaction_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE INDEX IF NOT EXISTS idx_turns_role       ON turns (role);
CREATE INDEX IF NOT EXISTS idx_transitions_count ON role_transitions (count DESC);
CREATE INDEX IF NOT EXISTS idx_actions_count    ON action_vocabulary (count DESC);
"""

START_SENTINEL = "START"
END_SENTINEL = "END"


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """Open the interaction DB, applying the schema.

    config.INTERACTION_DB is read at call time (not captured at import) so
    tests can repoint the whole layer by patching the config module.
    """
    config.INTERACTION_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.INTERACTION_DB)
    try:
        apply_schema(conn, SCHEMA)
        # WAL with a relaxed sync mode: this database is a derived artifact
        # that re-ingesting regenerates, so a little crash-durability is a
        # fine trade for a large bulk-write speedup.
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        yield conn
        conn.commit()
    finally:
        conn.close()


def _action_name_and_arity(action_text: str) -> tuple[str, int]:
    """Split `set_heat(temperature=100)` into ("set_heat", 1).

    Actions are written as calls, but this deliberately does not try to be a
    parser for them: anything that isn't call-shaped is recorded under its
    whole text with arity 0, so unusual notation is still counted rather
    than silently dropped.
    """
    text = action_text.strip()
    open_paren = text.find("(")
    if open_paren == -1 or not text.endswith(")"):
        return text, 0

    name = text[:open_paren].strip()
    inner = text[open_paren + 1:-1].strip()
    if not name:
        return text, 0
    if not inner:
        return name, 0

    # Count top-level commas only, so nested calls and quoted commas don't
    # inflate the arity.
    depth = 0
    args = 1
    in_quote = ""
    for ch in inner:
        if in_quote:
            if ch == in_quote:
                in_quote = ""
        elif ch in "\"'":
            in_quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            args += 1
    return name, args


def learn_from_conversations(conversations: Iterable[Conversation],
                              source: str = "") -> dict:
    """Record a file's conversations and merge its aggregate counts.

    Everything is accumulated in memory first and written in one
    transaction -- see the module docstring.
    """
    conversations = list(conversations)

    transitions: Counter[tuple[str, str]] = Counter()
    role_counts: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    action_arity: dict[str, int] = {}
    action_example: dict[str, str] = {}
    n_exchanges = 0

    for conv in conversations:
        roles = conv.roles()
        prev = START_SENTINEL
        for role in roles:
            transitions[(prev, role)] += 1
            role_counts[role] += 1
            prev = role
        transitions[(prev, END_SENTINEL)] += 1
        n_exchanges += len(conv.exchanges())

        for action_text in conv.actions():
            name, arity = _action_name_and_arity(action_text)
            actions[name] += 1
            action_arity.setdefault(name, arity)
            action_example.setdefault(name, action_text)

    with connect() as conn:
        for conv in conversations:
            cur = conn.execute(
                "INSERT INTO conversations (source, line_no, context, n_turns) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(source, line_no) DO UPDATE SET "
                "  context = excluded.context, n_turns = excluded.n_turns",
                (source, conv.line_no, conv.context, len(conv.turns)),
            )
            conv_id = cur.lastrowid
            if not conv_id:
                row = conn.execute(
                    "SELECT id FROM conversations WHERE source = ? AND line_no = ?",
                    (source, conv.line_no),
                ).fetchone()
                conv_id = row[0]
            # Re-ingesting an edited file replaces its turns rather than
            # accumulating duplicates alongside the old ones.
            conn.execute("DELETE FROM turns WHERE conversation_id = ?", (conv_id,))
            conn.executemany(
                "INSERT INTO turns (conversation_id, position, role, text) VALUES (?, ?, ?, ?)",
                [(conv_id, i, t.role, t.text) for i, t in enumerate(conv.turns)],
            )

        if transitions:
            conn.executemany(
                "INSERT INTO role_transitions (from_role, to_role, count) VALUES (?, ?, ?) "
                "ON CONFLICT(from_role, to_role) DO UPDATE SET count = count + excluded.count",
                [(f, t, c) for (f, t), c in transitions.items()],
            )
        if role_counts:
            conn.executemany(
                "INSERT INTO role_counts (role, count) VALUES (?, ?) "
                "ON CONFLICT(role) DO UPDATE SET count = count + excluded.count",
                list(role_counts.items()),
            )
        if actions:
            conn.executemany(
                "INSERT INTO action_vocabulary (name, arity, count, example) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET count = count + excluded.count",
                [(n, action_arity[n], c, action_example.get(n)) for n, c in actions.items()],
            )
        conn.executemany(
            "INSERT INTO interaction_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET "
            "  value = CAST(CAST(value AS INTEGER) + CAST(excluded.value AS INTEGER) AS TEXT)",
            [("conversations_seen", str(len(conversations))),
             ("exchanges_seen", str(n_exchanges))],
        )

    return {
        "conversations": len(conversations),
        "turns": sum(len(c.turns) for c in conversations),
        "exchanges": n_exchanges,
        "actions": len(actions),
    }


# --- reads ------------------------------------------------------------------

def stats() -> dict:
    with connect() as conn:
        def count(table: str) -> int:
            return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

        meta = dict(conn.execute("SELECT key, value FROM interaction_meta"))
        by_role = dict(conn.execute("SELECT role, count FROM role_counts ORDER BY role"))
        return {
            "conversations": count("conversations"),
            "turns": count("turns"),
            "distinct_actions": count("action_vocabulary"),
            "role_transitions": count("role_transitions"),
            "exchanges_seen": int(meta.get("exchanges_seen", 0)),
            "turns_by_role": by_role,
        }


def top_actions(limit: int = 20) -> list[tuple]:
    with connect() as conn:
        return conn.execute(
            "SELECT name, arity, count, example FROM action_vocabulary "
            "ORDER BY count DESC, name LIMIT ?",
            (limit,),
        ).fetchall()


def top_transitions(limit: int = 20) -> list[tuple]:
    with connect() as conn:
        return conn.execute(
            "SELECT from_role, to_role, count FROM role_transitions "
            "ORDER BY count DESC, from_role LIMIT ?",
            (limit,),
        ).fetchall()


def sample_exchanges(limit: int = 5) -> list[tuple[str, str]]:
    """A few (ask, response) pairs, for eyeballing what was actually learned."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT conversation_id, position, role, text FROM turns "
            "ORDER BY conversation_id, position"
        ).fetchall()
    pairs: list[tuple[str, str]] = []
    pending: str | None = None
    for _, _, role, text in rows:
        if role == ASK:
            pending = text
        elif role == "RESPONSE" and pending is not None:
            pairs.append((pending, text))
            pending = None
            if len(pairs) >= limit:
                break
    return pairs
