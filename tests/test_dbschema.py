"""
Schema drift is what broke `ingest`: the grammar database on disk had been
written by an older revision whose `grammar_rules` table had
`example`/`counter_example` columns and no `tier`. Because the schema is
applied as `CREATE TABLE IF NOT EXISTS`, the stale table was left untouched
and the very next statement -- `CREATE INDEX ... ON grammar_rules(tier)` --
failed with `no such column: tier`, from the middle of an ingest run.

These tests pin the behaviour that replaced it: drifted tables are rebuilt,
accumulated data survives, and a table that cannot be migrated safely says
so instead of guessing.
"""
import sqlite3

import pytest

from pattern_learner.dbschema import SchemaMigrationError, apply_schema


LEGACY_GRAMMAR = """
CREATE TABLE grammar_rules (
    category        TEXT NOT NULL,
    name            TEXT NOT NULL,
    explanation     TEXT NOT NULL,
    example         TEXT,
    counter_example TEXT,
    pattern         TEXT
);
CREATE INDEX idx_rules_category ON grammar_rules(category);
CREATE TABLE pos_ngrams (
    n       INTEGER NOT NULL,
    ngram   TEXT NOT NULL,
    count   INTEGER NOT NULL DEFAULT 0,
    example TEXT,
    PRIMARY KEY (n, ngram)
);
"""


def test_stale_table_is_rebuilt_rather_than_left_broken(tmp_path):
    """The exact failure that broke ingest, reduced to its essentials."""
    db = tmp_path / "grammar.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript(LEGACY_GRAMMAR)
    conn.commit()

    from pattern_learner.grammar.store import SCHEMA

    # Before the fix this raised OperationalError("no such column: tier").
    rebuilt = apply_schema(conn, SCHEMA, regenerable={"grammar_rules"})

    assert rebuilt == ["grammar_rules"]
    columns = [r[1] for r in conn.execute("PRAGMA table_info(grammar_rules)")]
    assert "tier" in columns and "rule_id" in columns
    assert "counter_example" not in columns


def test_rebuild_recreates_the_indexes_on_the_new_table(tmp_path):
    """A renamed table takes its indexes with it, keeping their names. If
    they are not dropped first, `CREATE INDEX IF NOT EXISTS` sees the name
    already in use and silently does nothing -- leaving the rebuilt table
    with no indexes at all and no error to say so."""
    db = tmp_path / "grammar.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript(LEGACY_GRAMMAR)
    conn.commit()

    from pattern_learner.grammar.store import SCHEMA
    apply_schema(conn, SCHEMA, regenerable={"grammar_rules"})

    indexed = {
        r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' "
            "AND tbl_name = 'grammar_rules' AND sql IS NOT NULL"
        )
    }
    assert {"idx_rules_category", "idx_rules_tier"} <= indexed


def test_accumulated_data_survives_a_rebuild(tmp_path):
    """Learned statistics are the expensive part -- they come from ingesting
    the whole corpus. Rebuilding grammar_rules alongside them must not
    discard them, which is what made a blanket "delete the database" fix
    unattractive in the first place."""
    db = tmp_path / "grammar.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript(LEGACY_GRAMMAR)
    conn.executemany(
        "INSERT INTO pos_ngrams (n, ngram, count) VALUES (?, ?, ?)",
        [(3, "DET|NOUN|VERB", 91), (3, "NOUN|VERB|ADP", 47)],
    )
    conn.commit()

    from pattern_learner.grammar.store import SCHEMA
    apply_schema(conn, SCHEMA, regenerable={"grammar_rules"})

    rows = dict(conn.execute("SELECT ngram, count FROM pos_ngrams"))
    assert rows == {"DET|NOUN|VERB": 91, "NOUN|VERB|ADP": 47}


def test_non_regenerable_table_carries_its_shared_columns_across(tmp_path):
    db = tmp_path / "t.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT NOT NULL);"
    )
    conn.execute("INSERT INTO notes (id, body) VALUES (1, 'kept')")
    conn.commit()

    new_schema = """
    CREATE TABLE IF NOT EXISTS notes (
        id     INTEGER PRIMARY KEY,
        body   TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'unknown'
    );
    """
    assert apply_schema(conn, new_schema) == ["notes"]
    assert conn.execute("SELECT id, body, source FROM notes").fetchall() == [
        (1, "kept", "unknown")
    ]


def test_unmigratable_table_raises_instead_of_dropping_data(tmp_path):
    """A new NOT NULL column with no default leaves existing rows with no
    value to carry over. Silently dropping them, or inventing values, would
    both be worse than refusing."""
    db = tmp_path / "t.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT);")
    conn.execute("INSERT INTO notes (id, body) VALUES (1, 'kept')")
    conn.commit()

    new_schema = """
    CREATE TABLE IF NOT EXISTS notes (
        id     INTEGER PRIMARY KEY,
        body   TEXT,
        author TEXT NOT NULL
    );
    """
    with pytest.raises(SchemaMigrationError, match="author"):
        apply_schema(conn, new_schema)

    # The original table is untouched, so nothing is lost by the refusal.
    assert conn.execute("SELECT body FROM notes").fetchone() == ("kept",)


def test_current_database_is_left_alone(tmp_path):
    """The common path: nothing to migrate, no rebuild, no churn."""
    db = tmp_path / "t.sqlite3"
    conn = sqlite3.connect(db)
    schema = """
    CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY, body TEXT);
    CREATE INDEX IF NOT EXISTS idx_notes_body ON notes(body);
    """
    assert apply_schema(conn, schema) == []      # fresh database
    conn.execute("INSERT INTO notes (id, body) VALUES (1, 'kept')")
    conn.commit()
    assert apply_schema(conn, schema) == []      # already current
    assert conn.execute("SELECT body FROM notes").fetchone() == ("kept",)


def test_leftover_migration_table_is_cleaned_up(tmp_path):
    """A migration interrupted mid-flight leaves a parked table behind. The
    next connect should clear it rather than trip over it."""
    db = tmp_path / "t.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE notes (id INTEGER PRIMARY KEY);"
        "CREATE TABLE _mig_old_notes (id INTEGER PRIMARY KEY);"
    )
    conn.commit()

    apply_schema(conn, "CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY);")

    remaining = [
        r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE '_mig_old_%'"
        )
    ]
    assert remaining == []


def test_grammar_store_reseeds_after_its_rules_table_is_rebuilt(tmp_path, monkeypatch):
    """Dropping grammar_rules without clearing the seed marker would leave
    the store convinced it was already seeded, and every curated rule gone."""
    import pattern_learner.config as config
    from pattern_learner.grammar import store

    db = tmp_path / "grammar.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript(LEGACY_GRAMMAR)
    conn.executescript(
        "CREATE TABLE learning_meta (key TEXT PRIMARY KEY, value TEXT);"
    )
    conn.execute(
        "INSERT INTO learning_meta (key, value) VALUES ('seed_version', ?)",
        (store.SEED_VERSION,),
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(config, "GRAMMAR_DB", db)
    store.ensure_seeded()

    with store.connect() as c:
        n_rules = c.execute("SELECT count(*) FROM grammar_rules").fetchone()[0]
    assert n_rules > 0, "curated rules must be restored after a rebuild"
