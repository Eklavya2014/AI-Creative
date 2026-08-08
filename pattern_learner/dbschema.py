"""
Schema application with migration for the project's SQLite stores.

Every store here declares its tables as a block of `CREATE TABLE IF NOT
EXISTS` statements and runs it on each connect. That is fine while a schema
never changes, and silently broken the moment one does: `IF NOT EXISTS`
leaves an out-of-date table exactly as it is, so the code goes on issuing
queries against columns that were never added. The failure surfaces far from
its cause -- a database written by an older revision of `grammar/store.py`
kept a `grammar_rules` table with `example`/`counter_example` columns, and
the first thing to notice was `CREATE INDEX ... ON grammar_rules(tier)`
raising `sqlite3.OperationalError: no such column: tier` from the middle of
an ingest run.

`apply_schema` closes that gap. It compares the live database against the
schema the code expects and rebuilds any table that has drifted, then
applies the schema as before.

Two kinds of table need different handling:

  * Derived tables whose contents the code can regenerate (curated grammar
    rules come from `seed_rules.py`) are dropped and recreated. Callers name
    them in `regenerable`.
  * Everything else holds accumulated data that would be expensive or
    impossible to recover, so a rebuild copies every column the old and new
    tables share and leaves the rest at their defaults.

A table that has drifted in a way neither path can handle -- a new
`NOT NULL` column with no default, on a table that is not regenerable --
raises rather than guessing, because either dropping the data or inventing
values for it would be a worse outcome than a clear error.
"""
from __future__ import annotations

import logging
import sqlite3
from typing import Iterable

logger = logging.getLogger("pattern_learner.dbschema")

# Prefix for the temporary name a table is parked under while its
# replacement is created. Anything left behind by an interrupted migration
# is cleaned up on the next connect.
_MIG_PREFIX = "_mig_old_"


class SchemaMigrationError(RuntimeError):
    """A table has drifted in a way that cannot be migrated automatically."""


def _columns(conn: sqlite3.Connection, table: str) -> dict[str, sqlite3.Row]:
    """{column_name: pragma row} for `table`; empty if it does not exist."""
    rows = conn.execute(f"PRAGMA table_info({_quote(table)})").fetchall()
    return {r[1]: r for r in rows}


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _expected_schema(schema_sql: str) -> dict[str, dict[str, sqlite3.Row]]:
    """Column layout the schema produces, per table.

    Read out of a scratch in-memory database rather than parsed out of the
    DDL text: SQLite itself is the only reliable interpreter of its own
    column syntax, and the answer is exact.
    """
    ref = sqlite3.connect(":memory:")
    try:
        ref.executescript(schema_sql)
        tables = [
            r[0] for r in ref.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%'"
            )
        ]
        return {t: _columns(ref, t) for t in tables}
    finally:
        ref.close()


def _drop_stale_migration_tables(conn: sqlite3.Connection) -> None:
    """Remove leftovers from a migration interrupted partway through."""
    leftovers = [
        r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE ?",
            (_MIG_PREFIX + "%",),
        )
    ]
    for name in leftovers:
        logger.warning("dropping leftover migration table %s", name)
        conn.execute(f"DROP TABLE IF EXISTS {_quote(name)}")


def _can_copy(missing: Iterable[sqlite3.Row]) -> bool:
    """Whether rows survive a copy that leaves `missing` columns unset.

    A column the old table lacks is filled by its default. That works unless
    the column is `NOT NULL` without one -- with the exception of an INTEGER
    PRIMARY KEY, which SQLite fills from the rowid.
    """
    for row in missing:
        _, _, decl_type, notnull, default, pk = row
        if not notnull or default is not None:
            continue
        if pk and (decl_type or "").upper() == "INTEGER":
            continue
        return False
    return True


def apply_schema(
    conn: sqlite3.Connection,
    schema_sql: str,
    *,
    regenerable: Iterable[str] = (),
) -> list[str]:
    """Bring `conn` up to `schema_sql`, migrating drifted tables first.

    Returns the names of the tables that had to be rebuilt -- empty on the
    common path, where the database already matches. Callers that cache a
    "already populated" marker should treat a non-empty result as a signal
    to re-populate the tables named in it.
    """
    regenerable = set(regenerable)
    expected = _expected_schema(schema_sql)

    _drop_stale_migration_tables(conn)

    stale: list[tuple[str, list[str]]] = []   # (table, columns shared with the old one)
    for table, want in expected.items():
        have = _columns(conn, table)
        if not have or set(want) <= set(have):
            continue   # absent (the schema will create it) or already current

        shared = [c for c in want if c in have]
        if table not in regenerable:
            missing = [want[c] for c in want if c not in have]
            if not _can_copy(missing):
                unfillable = ", ".join(
                    want[c][1] for c in want if c not in have and not _can_copy([want[c]])
                )
                raise SchemaMigrationError(
                    f"table {table!r} in this database predates the current schema and "
                    f"cannot be migrated automatically: the new column(s) {unfillable} "
                    f"are NOT NULL with no default, so existing rows have no value to "
                    f"carry over. Delete the database file to rebuild it from scratch "
                    f"(re-ingesting regenerates it), or migrate it by hand."
                )
        stale.append((table, shared))

    if not stale:
        conn.executescript(schema_sql)
        return []

    # Park each drifted table under a temporary name. Its indexes follow it
    # there and keep their original names, which would make the schema's
    # `CREATE INDEX IF NOT EXISTS` a silent no-op and leave the rebuilt
    # table unindexed -- so they are dropped explicitly here.
    for table, _ in stale:
        parked = _MIG_PREFIX + table
        logger.warning(
            "table %r does not match the current schema; rebuilding it", table
        )
        conn.execute(f"ALTER TABLE {_quote(table)} RENAME TO {_quote(parked)}")
        index_names = [
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = ? "
                "AND sql IS NOT NULL",
                (parked,),
            )
        ]
        for index in index_names:
            conn.execute(f"DROP INDEX IF EXISTS {_quote(index)}")

    conn.executescript(schema_sql)

    for table, shared in stale:
        parked = _MIG_PREFIX + table
        if table not in regenerable and shared:
            cols = ", ".join(_quote(c) for c in shared)
            conn.execute(
                f"INSERT OR IGNORE INTO {_quote(table)} ({cols}) "
                f"SELECT {cols} FROM {_quote(parked)}"
            )
            carried = conn.execute(
                f"SELECT count(*) FROM {_quote(table)}"
            ).fetchone()[0]
            logger.warning("  carried %d row(s) of %r across", carried, table)
        conn.execute(f"DROP TABLE {_quote(parked)}")

    conn.commit()
    return [t for t, _ in stale]
