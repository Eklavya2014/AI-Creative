"""
The English grammar knowledge base: a SQLite database holding everything
the system "knows" about English grammar, split into two layers:

  1. Curated seed rules (grammar/seed_rules.py) -- foundational,
     human-verified knowledge, seeded once on first use.
  2. Statistically learned patterns -- POS n-grams, dependency
     relations, and sentence-shape templates, incrementally accumulated
     every time a new document is ingested (grammar/extractor.py).

Keeping both in one queryable database means the system's "understanding"
of grammar is inspectable at any time (`pattern_learner.cli grammar-stats`)
rather than being buried inside opaque model weights.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterator

from pattern_learner.config import GRAMMAR_DB
from pattern_learner.grammar.seed_rules import SEED_RULES

SCHEMA = """
CREATE TABLE IF NOT EXISTS grammar_rules (
    category    TEXT NOT NULL,
    name        TEXT NOT NULL,
    explanation TEXT NOT NULL,
    example     TEXT NOT NULL,
    PRIMARY KEY (category, name)
);

CREATE TABLE IF NOT EXISTS pos_ngrams (
    n       INTEGER NOT NULL,
    ngram   TEXT NOT NULL,      -- POS tags joined with '|', e.g. "DET|NOUN|VERB"
    count   INTEGER NOT NULL DEFAULT 0,
    example TEXT,
    PRIMARY KEY (n, ngram)
);

CREATE TABLE IF NOT EXISTS dependency_patterns (
    head_pos TEXT NOT NULL,
    relation TEXT NOT NULL,      -- spaCy dependency label, e.g. "nsubj"
    child_pos TEXT NOT NULL,
    count    INTEGER NOT NULL DEFAULT 0,
    example  TEXT,
    PRIMARY KEY (head_pos, relation, child_pos)
);

CREATE TABLE IF NOT EXISTS sentence_templates (
    pattern TEXT PRIMARY KEY,    -- coarse POS shape of a whole sentence
    count   INTEGER NOT NULL DEFAULT 0,
    example TEXT
);

CREATE TABLE IF NOT EXISTS vocabulary_pos (
    word  TEXT NOT NULL,
    pos   TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (word, pos)
);

CREATE TABLE IF NOT EXISTS learning_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(GRAMMAR_DB)
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def ensure_seeded() -> None:
    with connect() as conn:
        row = conn.execute("SELECT value FROM learning_meta WHERE key = 'seeded'").fetchone()
        if row is not None:
            return
        conn.executemany(
            "INSERT OR IGNORE INTO grammar_rules (category, name, explanation, example) VALUES (?, ?, ?, ?)",
            SEED_RULES,
        )
        conn.execute(
            "INSERT INTO learning_meta (key, value) VALUES ('seeded', '1')"
        )


def upsert_count(table: str, key_cols: dict, example: str | None = None) -> None:
    """Generic increment-or-insert for the count-based learning tables."""
    with connect() as conn:
        cols = list(key_cols.keys())
        placeholders = ", ".join(["?"] * len(cols))
        col_names = ", ".join(cols)
        where_clause = " AND ".join(f"{c} = ?" for c in cols)
        values = list(key_cols.values())

        existing = conn.execute(
            f"SELECT count FROM {table} WHERE {where_clause}", values
        ).fetchone()
        if existing is None:
            conn.execute(
                f"INSERT INTO {table} ({col_names}, count, example) VALUES ({placeholders}, 1, ?)",
                values + [example],
            )
        else:
            conn.execute(
                f"UPDATE {table} SET count = count + 1 WHERE {where_clause}", values
            )


def bump_vocabulary(word: str, pos: str) -> None:
    with connect() as conn:
        existing = conn.execute(
            "SELECT count FROM vocabulary_pos WHERE word = ? AND pos = ?", (word, pos)
        ).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO vocabulary_pos (word, pos, count) VALUES (?, ?, 1)", (word, pos)
            )
        else:
            conn.execute(
                "UPDATE vocabulary_pos SET count = count + 1 WHERE word = ? AND pos = ?", (word, pos)
            )


def bump_meta_counter(key: str, by: int = 1) -> None:
    with connect() as conn:
        row = conn.execute("SELECT value FROM learning_meta WHERE key = ?", (key,)).fetchone()
        new_val = (int(row[0]) if row else 0) + by
        conn.execute(
            "INSERT OR REPLACE INTO learning_meta (key, value) VALUES (?, ?)", (key, str(new_val))
        )


def stats() -> dict:
    with connect() as conn:
        def count(table):
            return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

        sentences_seen = conn.execute(
            "SELECT value FROM learning_meta WHERE key = 'sentences_seen'"
        ).fetchone()

        return {
            "seed_rules": count("grammar_rules"),
            "learned_pos_ngrams": count("pos_ngrams"),
            "learned_dependency_patterns": count("dependency_patterns"),
            "learned_sentence_templates": count("sentence_templates"),
            "vocabulary_entries": count("vocabulary_pos"),
            "sentences_seen": int(sentences_seen[0]) if sentences_seen else 0,
        }


def most_common(table: str, limit: int = 20) -> list[tuple]:
    with connect() as conn:
        return conn.execute(
            f"SELECT * FROM {table} ORDER BY count DESC LIMIT ?", (limit,)
        ).fetchall()


def get_rules_by_category(category: str | None = None) -> list[tuple]:
    with connect() as conn:
        if category:
            return conn.execute(
                "SELECT category, name, explanation, example FROM grammar_rules WHERE category = ?",
                (category,),
            ).fetchall()
        return conn.execute(
            "SELECT category, name, explanation, example FROM grammar_rules ORDER BY category"
        ).fetchall()
