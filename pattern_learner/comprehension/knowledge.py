"""
The knowledge base built from what the documents actually say, as opposed
to the grammar database (which records how English is constructed) and the
neural model (which records token statistics).

The distinction matters for the system's central weakness. A small language
model trained on a small corpus memorizes text, so asking it "what is
photosynthesis?" gets a passage retrieved from the source. Nothing about
that is understanding, and no sampling temperature fixes it.

This module takes a different route to the same question. Rather than
predicting text, it extracts explicit structured facts -- what kind of
thing a concept is, what it does, what is done to it, how it is described,
what it appears alongside -- and stores them as data. A statement can then
be composed from those facts. The words are necessarily drawn from the
sources (that is where the information lives), but the sentences are built
by the system from atomic facts it isolated, not lifted from a paragraph
it saw.

That is information extraction, not human comprehension. It is honestly
described as: the system can state what it has recorded about a topic, with
counts and sources, and its statements are traceable to the documents that
produced them.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pattern_learner.config as config
from pattern_learner.dbschema import apply_schema

SCHEMA = """
CREATE TABLE IF NOT EXISTS concepts (
    concept       TEXT PRIMARY KEY,
    mention_count INTEGER NOT NULL DEFAULT 0,
    doc_count     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_concepts_mentions ON concepts(mention_count DESC);

-- "X is a Y": the genus a concept belongs to.
CREATE TABLE IF NOT EXISTS definitions (
    concept TEXT NOT NULL,
    genus   TEXT NOT NULL,
    count   INTEGER NOT NULL DEFAULT 0,
    source  TEXT,
    PRIMARY KEY (concept, genus)
);
CREATE INDEX IF NOT EXISTS idx_definitions_concept ON definitions(concept, count DESC);

-- Subject-verb-object facts.
CREATE TABLE IF NOT EXISTS relations (
    subject   TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object    TEXT NOT NULL,
    count     INTEGER NOT NULL DEFAULT 0,
    source    TEXT,
    PRIMARY KEY (subject, predicate, object)
);
CREATE INDEX IF NOT EXISTS idx_relations_subject ON relations(subject, count DESC);
CREATE INDEX IF NOT EXISTS idx_relations_object ON relations(object, count DESC);

-- Adjectives used to describe a concept.
CREATE TABLE IF NOT EXISTS attributes (
    concept   TEXT NOT NULL,
    adjective TEXT NOT NULL,
    count     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (concept, adjective)
);
CREATE INDEX IF NOT EXISTS idx_attributes_concept ON attributes(concept, count DESC);

-- Concepts appearing in the same sentence, for "related topics".
CREATE TABLE IF NOT EXISTS co_occurrence (
    concept_a TEXT NOT NULL,
    concept_b TEXT NOT NULL,
    count     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (concept_a, concept_b)
);
CREATE INDEX IF NOT EXISTS idx_cooc_a ON co_occurrence(concept_a, count DESC);

CREATE TABLE IF NOT EXISTS knowledge_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


def db_path() -> Path:
    return config.ROOT_DIR / "knowledge_db" / "knowledge.sqlite3"


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        apply_schema(conn, SCHEMA)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        yield conn
        conn.commit()
    finally:
        conn.close()


def bulk_merge(
    concepts: dict[str, int] | None = None,
    doc_concepts: set[str] | None = None,
    definitions: dict[tuple[str, str], int] | None = None,
    relations: dict[tuple[str, str, str], int] | None = None,
    attributes: dict[tuple[str, str], int] | None = None,
    co_occurrence: dict[tuple[str, str], int] | None = None,
    source: str | None = None,
    documents: int = 0,
) -> None:
    """Merge one document's extracted knowledge in a single transaction."""
    with connect() as conn:
        if concepts:
            conn.executemany(
                "INSERT INTO concepts (concept, mention_count, doc_count) VALUES (?, ?, 0) "
                "ON CONFLICT(concept) DO UPDATE SET mention_count = mention_count + excluded.mention_count",
                list(concepts.items()),
            )
        if doc_concepts:
            # doc_count is incremented once per concept per document, which
            # is what makes it a document-frequency signal rather than a
            # second copy of mention_count.
            conn.executemany(
                "INSERT INTO concepts (concept, mention_count, doc_count) VALUES (?, 0, 1) "
                "ON CONFLICT(concept) DO UPDATE SET doc_count = doc_count + 1",
                [(c,) for c in doc_concepts],
            )
        if definitions:
            conn.executemany(
                "INSERT INTO definitions (concept, genus, count, source) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(concept, genus) DO UPDATE SET count = count + excluded.count",
                [(c, g, n, source) for (c, g), n in definitions.items()],
            )
        if relations:
            conn.executemany(
                "INSERT INTO relations (subject, predicate, object, count, source) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(subject, predicate, object) DO UPDATE SET count = count + excluded.count",
                [(s, p, o, n, source) for (s, p, o), n in relations.items()],
            )
        if attributes:
            conn.executemany(
                "INSERT INTO attributes (concept, adjective, count) VALUES (?, ?, ?) "
                "ON CONFLICT(concept, adjective) DO UPDATE SET count = count + excluded.count",
                [(c, a, n) for (c, a), n in attributes.items()],
            )
        if co_occurrence:
            conn.executemany(
                "INSERT INTO co_occurrence (concept_a, concept_b, count) VALUES (?, ?, ?) "
                "ON CONFLICT(concept_a, concept_b) DO UPDATE SET count = count + excluded.count",
                [(a, b, n) for (a, b), n in co_occurrence.items()],
            )
        if documents:
            conn.execute(
                "INSERT INTO knowledge_meta (key, value) VALUES ('documents', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + ? AS TEXT)",
                (str(documents), documents),
            )


def stats() -> dict:
    with connect() as conn:
        def count(table: str) -> int:
            return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        docs = conn.execute(
            "SELECT value FROM knowledge_meta WHERE key = 'documents'"
        ).fetchone()
        return {
            "concepts": count("concepts"),
            "definitions": count("definitions"),
            "relations": count("relations"),
            "attributes": count("attributes"),
            "co_occurrence_pairs": count("co_occurrence"),
            "documents": int(docs[0]) if docs else 0,
        }


def top_concepts(limit: int = 20) -> list[tuple[str, int, int]]:
    with connect() as conn:
        return conn.execute(
            "SELECT concept, mention_count, doc_count FROM concepts "
            "ORDER BY mention_count DESC LIMIT ?", (limit,)
        ).fetchall()


def get_definitions(concept: str, limit: int = 3) -> list[tuple[str, int, str]]:
    with connect() as conn:
        return conn.execute(
            "SELECT genus, count, source FROM definitions WHERE concept = ? "
            "ORDER BY count DESC LIMIT ?", (concept.lower(), limit),
        ).fetchall()


def get_relations_as_subject(concept: str, limit: int = 8) -> list[tuple[str, str, int]]:
    with connect() as conn:
        return conn.execute(
            "SELECT predicate, object, count FROM relations WHERE subject = ? "
            "ORDER BY count DESC LIMIT ?", (concept.lower(), limit),
        ).fetchall()


def get_relations_as_object(concept: str, limit: int = 6) -> list[tuple[str, str, int]]:
    with connect() as conn:
        return conn.execute(
            "SELECT subject, predicate, count FROM relations WHERE object = ? "
            "ORDER BY count DESC LIMIT ?", (concept.lower(), limit),
        ).fetchall()


def get_attributes(concept: str, limit: int = 8) -> list[tuple[str, int]]:
    with connect() as conn:
        return conn.execute(
            "SELECT adjective, count FROM attributes WHERE concept = ? "
            "ORDER BY count DESC LIMIT ?", (concept.lower(), limit),
        ).fetchall()


def get_related(concept: str, limit: int = 8) -> list[tuple[str, int]]:
    with connect() as conn:
        return conn.execute(
            "SELECT concept_b, count FROM co_occurrence WHERE concept_a = ? "
            "ORDER BY count DESC LIMIT ?", (concept.lower(), limit),
        ).fetchall()


def knows_about(concept: str) -> bool:
    with connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM concepts WHERE concept = ?", (concept.lower(),)
        ).fetchone()
    return row is not None


def search_concepts(term: str, limit: int = 10) -> list[tuple[str, int]]:
    with connect() as conn:
        return conn.execute(
            "SELECT concept, mention_count FROM concepts WHERE concept LIKE ? "
            "ORDER BY mention_count DESC LIMIT ?", (f"%{term.lower()}%", limit),
        ).fetchall()
