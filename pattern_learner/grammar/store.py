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

Performance note -- why this module looks the way it does
---------------------------------------------------------
Grammar extraction is the hottest write path in the whole system: a single
average document produces tens of thousands of counter updates (every POS
bigram, every trigram, every dependency triple, every word). The obvious
implementation -- open a connection, run the schema, do one UPDATE, commit,
close, per counter -- costs an fsync per token and made ingestion take
minutes per document.

Three things fix that, and all three matter:
  * one long-lived connection per database path (opening a connection and
    re-running CREATE TABLE IF NOT EXISTS 50k times is pure overhead),
  * WAL journaling with synchronous=NORMAL (one fsync per transaction
    instead of several, and readers never block the writer),
  * bulk upserts: callers aggregate counts in memory and hand us whole
    batches, which go in as a single executemany inside a single
    transaction (`bulk_upsert_counts`).

`upsert_count`/`bump_vocabulary` are kept as single-row conveniences, but
anything in a loop should use the bulk API.
"""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import pattern_learner.grammar.seed_rules as seed_rules_module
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

-- `grammar-stats` and most_common() are all "top N by count" queries; without
-- these the DB has to sort the entire table every time it's inspected.
CREATE INDEX IF NOT EXISTS idx_pos_ngrams_count   ON pos_ngrams (n, count DESC);
CREATE INDEX IF NOT EXISTS idx_dep_count          ON dependency_patterns (count DESC);
CREATE INDEX IF NOT EXISTS idx_templates_count    ON sentence_templates (count DESC);
CREATE INDEX IF NOT EXISTS idx_vocab_count        ON vocabulary_pos (count DESC);
CREATE INDEX IF NOT EXISTS idx_rules_category     ON grammar_rules (category);
"""

# Columns added after the original schema shipped. SQLite has no
# "ADD COLUMN IF NOT EXISTS", so we diff against PRAGMA table_info and add
# what's missing -- existing databases upgrade in place instead of needing
# to be deleted and relearned from scratch.
_MIGRATIONS: dict[str, dict[str, str]] = {
    "grammar_rules": {
        "counter_example": "TEXT NOT NULL DEFAULT ''",
        "pattern": "TEXT NOT NULL DEFAULT ''",
    },
}

# The primary-key columns of each counter table, used to build the
# ON CONFLICT target for bulk upserts.
_KEY_COLUMNS: dict[str, tuple[str, ...]] = {
    "pos_ngrams": ("n", "ngram"),
    "dependency_patterns": ("head_pos", "relation", "child_pos"),
    "sentence_templates": ("pattern",),
    "vocabulary_pos": ("word", "pos"),
}

_HAS_EXAMPLE_COLUMN = {"pos_ngrams", "dependency_patterns", "sentence_templates"}

# One connection per database path. Keyed by path because the test suite (and
# anything embedding this) points GRAMMAR_DB at a temp file per case.
_connections: dict[str, sqlite3.Connection] = {}
_lock = threading.Lock()


def _open(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0, isolation_level="DEFERRED")
    # WAL: the writer no longer has to fsync the whole database on every
    # commit, and readers (grammar-stats while a watch loop is ingesting)
    # don't block. synchronous=NORMAL is the standard companion -- it can
    # lose the last transaction on an OS-level crash, which for a
    # regenerable statistics cache is a fine trade for the ~10x on writes.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-40000")  # ~40MB page cache
    conn.executescript(SCHEMA)
    _migrate(conn)
    conn.commit()
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    for table, columns in _MIGRATIONS.items():
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for column, decl in columns.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


def _get_conn() -> sqlite3.Connection:
    """The cached connection for whatever GRAMMAR_DB currently points at.

    GRAMMAR_DB is read from the module global on every call (not captured at
    import) so monkeypatching it -- as the tests do -- redirects the whole
    module at a different database.
    """
    key = str(GRAMMAR_DB)
    with _lock:
        conn = _connections.get(key)
        if conn is None:
            conn = _open(Path(GRAMMAR_DB))
            _connections[key] = conn
        return conn


def close_all() -> None:
    """Close every cached connection. Long-running processes never need this;
    it exists so tests and short-lived scripts can release file handles."""
    with _lock:
        for conn in _connections.values():
            try:
                conn.commit()
            finally:
                conn.close()
        _connections.clear()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """Yields the shared connection and commits on clean exit.

    Deliberately does *not* close: the connection is process-wide and reused.
    Rolls back on exception so a failed batch can't leave a half-written
    transaction open for the next caller.
    """
    conn = _get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def ensure_seeded() -> None:
    """Insert (or refresh) the curated rules.

    Versioned rather than once-only: the old implementation short-circuited
    on a 'seeded' marker, so every rule added to seed_rules.py after a
    database's first run was silently never inserted. Bumping SEED_VERSION
    now re-syncs existing databases in place.
    """
    version = str(getattr(seed_rules_module, "SEED_VERSION", 1))
    with connect() as conn:
        row = conn.execute(
            "SELECT value FROM learning_meta WHERE key = 'seed_version'"
        ).fetchone()
        if row is not None and row[0] == version:
            return

        conn.executemany(
            "INSERT INTO grammar_rules "
            "  (category, name, explanation, example, counter_example, pattern) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(category, name) DO UPDATE SET "
            "  explanation = excluded.explanation, "
            "  example = excluded.example, "
            "  counter_example = excluded.counter_example, "
            "  pattern = excluded.pattern",
            [_normalize_rule(r) for r in SEED_RULES],
        )
        conn.executemany(
            "INSERT OR REPLACE INTO learning_meta (key, value) VALUES (?, ?)",
            [("seeded", "1"), ("seed_version", version)],
        )


def _normalize_rule(rule: Sequence[str]) -> tuple[str, str, str, str, str, str]:
    """Accept both the legacy 4-tuple and the current 6-tuple rule shape."""
    padded = tuple(rule) + ("", "") * 3
    return padded[:6]  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Counter writes
# ---------------------------------------------------------------------------

def bulk_upsert_counts(
    table: str,
    rows: Iterable[tuple[tuple, int, str | None]],
    conn: sqlite3.Connection | None = None,
) -> int:
    """Add many counts at once: `rows` yields (key_tuple, count, example).

    This is the fast path the extractor uses. Everything lands in one
    executemany inside one transaction, so a 50,000-counter document costs a
    single commit rather than 50,000 of them.

    `example` is kept first-seen (COALESCE) to match the original behaviour,
    where the UPDATE branch never overwrote an existing example.
    """
    key_cols = _KEY_COLUMNS[table]
    payload = list(rows)
    if not payload:
        return 0

    conflict = ", ".join(key_cols)
    if table in _HAS_EXAMPLE_COLUMN:
        cols = ", ".join(key_cols) + ", count, example"
        placeholders = ", ".join(["?"] * (len(key_cols) + 2))
        sql = (
            f"INSERT INTO {table} ({cols}) VALUES ({placeholders}) "
            f"ON CONFLICT({conflict}) DO UPDATE SET "
            f"  count = count + excluded.count, "
            f"  example = COALESCE({table}.example, excluded.example)"
        )
        params = [tuple(key) + (count, example) for key, count, example in payload]
    else:
        cols = ", ".join(key_cols) + ", count"
        placeholders = ", ".join(["?"] * (len(key_cols) + 1))
        sql = (
            f"INSERT INTO {table} ({cols}) VALUES ({placeholders}) "
            f"ON CONFLICT({conflict}) DO UPDATE SET count = count + excluded.count"
        )
        params = [tuple(key) + (count,) for key, count, _ in payload]

    if conn is not None:
        conn.executemany(sql, params)
    else:
        with connect() as owned:
            owned.executemany(sql, params)
    return len(params)


def upsert_count(table: str, key_cols: dict, example: str | None = None,
                  count: int = 1) -> None:
    """Single-row increment-or-insert. Convenience wrapper; prefer
    `bulk_upsert_counts` for anything inside a loop."""
    ordered = _KEY_COLUMNS[table]
    key = tuple(key_cols[c] for c in ordered)
    bulk_upsert_counts(table, [(key, count, example)])


def bump_vocabulary(word: str, pos: str, count: int = 1) -> None:
    bulk_upsert_counts("vocabulary_pos", [((word, pos), count, None)])


def bump_meta_counter(key: str, by: int = 1, conn: sqlite3.Connection | None = None) -> None:
    sql = (
        "INSERT INTO learning_meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + ? AS TEXT)"
    )
    params = (key, str(by), by)
    if conn is not None:
        conn.execute(sql, params)
    else:
        with connect() as owned:
            owned.execute(sql, params)


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------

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
    """Returns (category, name, explanation, example, counter_example, pattern)."""
    cols = "category, name, explanation, example, counter_example, pattern"
    with connect() as conn:
        if category:
            return conn.execute(
                f"SELECT {cols} FROM grammar_rules WHERE category = ? ORDER BY name",
                (category,),
            ).fetchall()
        return conn.execute(
            f"SELECT {cols} FROM grammar_rules ORDER BY category, name"
        ).fetchall()


def rule_categories() -> list[tuple[str, int]]:
    with connect() as conn:
        return conn.execute(
            "SELECT category, COUNT(*) FROM grammar_rules GROUP BY category ORDER BY category"
        ).fetchall()
