"""
The English grammar knowledge base: a SQLite database holding everything
the system "knows" about English grammar, in two layers:

  1. Curated seed knowledge (grammar/seed_rules.py) -- structured rules with
     explanations, correct and incorrect examples, exceptions, and
     cross-links, plus reference tables (irregular verbs, irregular plurals,
     modal meanings, confusable-word tests).
  2. Statistically learned patterns -- POS n-grams, dependency relations,
     and sentence-shape templates accumulated from every ingested document
     (grammar/extractor.py).

Keeping both in one queryable database means the system's understanding of
grammar is inspectable at any time rather than being buried in opaque model
weights.

Performance note: the write path here is bulk-oriented on purpose. An
earlier version opened a fresh connection, re-ran the schema, and committed
once per n-gram, which meant roughly a million connect/commit cycles per
megabyte of ingested text and made ingestion effectively never finish. All
learned-pattern writes now arrive pre-aggregated from the extractor and go
in as a single batched, indexed transaction.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterable, Iterator

import pattern_learner.config as config
from pattern_learner.dbschema import apply_schema
from pattern_learner.grammar.seed_rules import (
    ALL_RULES,
    CONFUSABLE_TESTS,
    IRREGULAR_PLURALS,
    IRREGULAR_VERBS,
    MODAL_MEANINGS,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS grammar_rules (
    rule_id     TEXT PRIMARY KEY,
    category    TEXT NOT NULL,
    name        TEXT NOT NULL,
    tier        INTEGER NOT NULL,
    explanation TEXT NOT NULL,
    correct     TEXT NOT NULL DEFAULT '',   -- newline-separated examples
    incorrect   TEXT NOT NULL DEFAULT '',   -- newline-separated counter-examples
    pattern     TEXT,
    exceptions  TEXT NOT NULL DEFAULT '',
    related     TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_rules_category ON grammar_rules(category);
CREATE INDEX IF NOT EXISTS idx_rules_tier ON grammar_rules(tier);

CREATE TABLE IF NOT EXISTS irregular_verbs (
    base            TEXT PRIMARY KEY,
    past            TEXT NOT NULL,
    past_participle TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS irregular_plurals (
    singular TEXT PRIMARY KEY,
    plural   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS modal_meanings (
    modal   TEXT PRIMARY KEY,
    meaning TEXT NOT NULL,
    example TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS confusable_tests (
    pair TEXT PRIMARY KEY,
    test TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pos_ngrams (
    n       INTEGER NOT NULL,
    ngram   TEXT NOT NULL,      -- POS tags joined with '|', e.g. "DET|NOUN|VERB"
    count   INTEGER NOT NULL DEFAULT 0,
    example TEXT,
    PRIMARY KEY (n, ngram)
);
CREATE INDEX IF NOT EXISTS idx_ngrams_count ON pos_ngrams(n, count DESC);

CREATE TABLE IF NOT EXISTS dependency_patterns (
    head_pos  TEXT NOT NULL,
    relation  TEXT NOT NULL,     -- spaCy dependency label, e.g. "nsubj"
    child_pos TEXT NOT NULL,
    count     INTEGER NOT NULL DEFAULT 0,
    example   TEXT,
    PRIMARY KEY (head_pos, relation, child_pos)
);
CREATE INDEX IF NOT EXISTS idx_deps_count ON dependency_patterns(count DESC);

CREATE TABLE IF NOT EXISTS sentence_templates (
    pattern TEXT PRIMARY KEY,
    count   INTEGER NOT NULL DEFAULT 0,
    example TEXT
);
CREATE INDEX IF NOT EXISTS idx_templates_count ON sentence_templates(count DESC);

CREATE TABLE IF NOT EXISTS vocabulary_pos (
    word  TEXT NOT NULL,
    pos   TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (word, pos)
);
CREATE INDEX IF NOT EXISTS idx_vocab_count ON vocabulary_pos(count DESC);

CREATE TABLE IF NOT EXISTS learning_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

# Bumped whenever seed content changes, so an existing database re-seeds
# itself instead of silently serving stale rules.
SEED_VERSION = "2"


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    config.GRAMMAR_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.GRAMMAR_DB)
    try:
        # grammar_rules is regenerable: every row in it comes from
        # seed_rules.py, so a database written against an older column
        # layout is rebuilt rather than migrated. The learned statistical
        # tables (pos_ngrams, dependency_patterns, ...) are accumulated from
        # ingested text and are carried across instead.
        rebuilt = apply_schema(conn, SCHEMA, regenerable={"grammar_rules"})
        if "grammar_rules" in rebuilt:
            # The rules are gone; drop the marker so ensure_seeded refills
            # them instead of trusting a version that no longer describes
            # the table's contents.
            conn.execute("DELETE FROM learning_meta WHERE key = 'seed_version'")
            conn.commit()
        # WAL plus a relaxed sync mode: this database is a rebuildable
        # derived artifact (re-ingesting regenerates it), so trading a
        # little crash-durability for a large bulk-write speedup is the
        # right call here.
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        yield conn
        conn.commit()
    finally:
        conn.close()


def ensure_seeded(force: bool = False) -> bool:
    """Populate curated knowledge. Returns True if seeding actually ran.

    Idempotent: repeated calls are cheap no-ops once the current
    SEED_VERSION is present.
    """
    with connect() as conn:
        row = conn.execute(
            "SELECT value FROM learning_meta WHERE key = 'seed_version'"
        ).fetchone()
        if row is not None and row[0] == SEED_VERSION and not force:
            return False

        conn.executemany(
            "INSERT OR REPLACE INTO grammar_rules "
            "(rule_id, category, name, tier, explanation, correct, incorrect, "
            " pattern, exceptions, related) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    r.rule_id, r.category, r.name, r.tier, r.explanation,
                    "\n".join(r.correct), "\n".join(r.incorrect),
                    r.pattern, "\n".join(r.exceptions), "\n".join(r.related),
                )
                for r in ALL_RULES
            ],
        )
        conn.executemany(
            "INSERT OR REPLACE INTO irregular_verbs (base, past, past_participle) VALUES (?, ?, ?)",
            [(base, past, pp) for base, (past, pp) in IRREGULAR_VERBS.items()],
        )
        conn.executemany(
            "INSERT OR REPLACE INTO irregular_plurals (singular, plural) VALUES (?, ?)",
            list(IRREGULAR_PLURALS.items()),
        )
        conn.executemany(
            "INSERT OR REPLACE INTO modal_meanings (modal, meaning, example) VALUES (?, ?, ?)",
            [(m, meaning, ex) for m, (meaning, ex) in MODAL_MEANINGS.items()],
        )
        conn.executemany(
            "INSERT OR REPLACE INTO confusable_tests (pair, test) VALUES (?, ?)",
            list(CONFUSABLE_TESTS.items()),
        )
        conn.execute(
            "INSERT OR REPLACE INTO learning_meta (key, value) VALUES ('seed_version', ?)",
            (SEED_VERSION,),
        )
        return True


# ---------------------------------------------------------------------------
# Bulk write path -- used by the extractor
# ---------------------------------------------------------------------------

def bulk_merge_counts(
    pos_ngrams: dict[tuple[int, str], int] | None = None,
    dependencies: dict[tuple[str, str, str], int] | None = None,
    templates: dict[str, int] | None = None,
    vocabulary: dict[tuple[str, str], int] | None = None,
    examples: dict[str, str] | None = None,
    sentences_seen: int = 0,
) -> None:
    """Merge a batch of pre-aggregated counts into the database in one
    transaction.

    The extractor counts everything for a whole document in memory first and
    calls this once, rather than issuing a statement per observation. The
    `ON CONFLICT ... DO UPDATE` clauses make each merge an atomic
    insert-or-increment, so counts accumulate correctly across documents.
    """
    examples = examples or {}

    with connect() as conn:
        if pos_ngrams:
            conn.executemany(
                "INSERT INTO pos_ngrams (n, ngram, count, example) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(n, ngram) DO UPDATE SET count = count + excluded.count",
                [(n, ng, c, examples.get(f"ngram:{n}:{ng}"))
                 for (n, ng), c in pos_ngrams.items()],
            )
        if dependencies:
            conn.executemany(
                "INSERT INTO dependency_patterns (head_pos, relation, child_pos, count, example) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(head_pos, relation, child_pos) DO UPDATE SET count = count + excluded.count",
                [(h, r, c_pos, cnt, examples.get(f"dep:{h}:{r}:{c_pos}"))
                 for (h, r, c_pos), cnt in dependencies.items()],
            )
        if templates:
            conn.executemany(
                "INSERT INTO sentence_templates (pattern, count, example) VALUES (?, ?, ?) "
                "ON CONFLICT(pattern) DO UPDATE SET count = count + excluded.count",
                [(p, c, examples.get(f"tpl:{p}")) for p, c in templates.items()],
            )
        if vocabulary:
            conn.executemany(
                "INSERT INTO vocabulary_pos (word, pos, count) VALUES (?, ?, ?) "
                "ON CONFLICT(word, pos) DO UPDATE SET count = count + excluded.count",
                [(w, p, c) for (w, p), c in vocabulary.items()],
            )
        if sentences_seen:
            conn.execute(
                "INSERT INTO learning_meta (key, value) VALUES ('sentences_seen', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + ? AS TEXT)",
                (str(sentences_seen), sentences_seen),
            )


# ---------------------------------------------------------------------------
# Read path
# ---------------------------------------------------------------------------

def stats() -> dict:
    with connect() as conn:
        def count(table: str) -> int:
            return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

        sentences = conn.execute(
            "SELECT value FROM learning_meta WHERE key = 'sentences_seen'"
        ).fetchone()

        return {
            "seed_rules": count("grammar_rules"),
            "irregular_verbs": count("irregular_verbs"),
            "irregular_plurals": count("irregular_plurals"),
            "learned_pos_ngrams": count("pos_ngrams"),
            "learned_dependency_patterns": count("dependency_patterns"),
            "learned_sentence_templates": count("sentence_templates"),
            "vocabulary_entries": count("vocabulary_pos"),
            "sentences_seen": int(sentences[0]) if sentences else 0,
        }


def get_rules(category: str | None = None, tier: int | None = None) -> list[dict]:
    query = ("SELECT rule_id, category, name, tier, explanation, correct, incorrect, "
             "pattern, exceptions, related FROM grammar_rules")
    clauses, params = [], []
    if category:
        clauses.append("category = ?")
        params.append(category)
    if tier is not None:
        clauses.append("tier = ?")
        params.append(tier)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY tier, category, rule_id"

    with connect() as conn:
        rows = conn.execute(query, params).fetchall()

    def split(value: str) -> list[str]:
        return [line for line in value.split("\n") if line]

    return [
        {
            "rule_id": r[0], "category": r[1], "name": r[2], "tier": r[3],
            "explanation": r[4], "correct": split(r[5]), "incorrect": split(r[6]),
            "pattern": r[7], "exceptions": split(r[8]), "related": split(r[9]),
        }
        for r in rows
    ]


def get_rule(rule_id: str) -> dict | None:
    matches = [r for r in get_rules() if r["rule_id"] == rule_id]
    return matches[0] if matches else None


def search_rules(term: str) -> list[dict]:
    term_lower = term.lower()
    return [
        r for r in get_rules()
        if term_lower in r["rule_id"].lower()
        or term_lower in r["name"].lower()
        or term_lower in r["explanation"].lower()
        or term_lower in r["category"].lower()
    ]


def lookup_irregular_verb(base: str) -> tuple[str, str] | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT past, past_participle FROM irregular_verbs WHERE base = ?", (base.lower(),)
        ).fetchone()
    return (row[0], row[1]) if row else None


def lookup_irregular_plural(singular: str) -> str | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT plural FROM irregular_plurals WHERE singular = ?", (singular.lower(),)
        ).fetchone()
    return row[0] if row else None


def most_common(table: str, limit: int = 20) -> list[tuple]:
    allowed = {"pos_ngrams", "dependency_patterns", "sentence_templates", "vocabulary_pos"}
    if table not in allowed:
        raise ValueError(f"table must be one of {sorted(allowed)}, got {table!r}")
    with connect() as conn:
        return conn.execute(
            f"SELECT * FROM {table} ORDER BY count DESC LIMIT ?", (limit,)
        ).fetchall()


def ngram_is_attested(tags: Iterable[str]) -> int:
    """How many times this exact POS sequence was seen in ingested text.

    Zero means the system has never observed the construction, which the
    checker treats as weak evidence of an unusual (not necessarily wrong)
    sequence.
    """
    tag_list = list(tags)
    key = "|".join(tag_list)
    with connect() as conn:
        row = conn.execute(
            "SELECT count FROM pos_ngrams WHERE n = ? AND ngram = ?", (len(tag_list), key)
        ).fetchone()
    return row[0] if row else 0
