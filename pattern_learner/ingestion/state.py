"""
Tracks which files in the incoming folder have already been ingested, keyed
by content hash (not filename/mtime) so that renaming a file, or a cloud
sync tool touching its mtime, doesn't trigger a wasteful re-ingest -- and so
that editing a file's content *does* get picked up even if the filename is
unchanged.
"""
from __future__ import annotations

import hashlib
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from pattern_learner.config import STATE_DB

SCHEMA = """
CREATE TABLE IF NOT EXISTS ingested_files (
    file_hash   TEXT PRIMARY KEY,
    path        TEXT NOT NULL,
    ingested_at REAL NOT NULL,
    char_count  INTEGER NOT NULL,
    status      TEXT NOT NULL DEFAULT 'ok'
);

CREATE TABLE IF NOT EXISTS learning_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type  TEXT NOT NULL,
    detail      TEXT NOT NULL,
    created_at  REAL NOT NULL
);
"""


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(STATE_DB)
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def is_ingested(file_hash: str) -> bool:
    with _connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM ingested_files WHERE file_hash = ? AND status = 'ok'", (file_hash,)
        ).fetchone()
        return row is not None


def mark_ingested(file_hash: str, path: Path, char_count: int, status: str = "ok") -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO ingested_files (file_hash, path, ingested_at, char_count, status) "
            "VALUES (?, ?, ?, ?, ?)",
            (file_hash, str(path), time.time(), char_count, status),
        )


def log_event(event_type: str, detail: str) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO learning_events (event_type, detail, created_at) VALUES (?, ?, ?)",
            (event_type, detail, time.time()),
        )


def count_ingested(status: str = "ok") -> int:
    with _connect() as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM ingested_files WHERE status = ?", (status,)
        ).fetchone()
        return row[0] if row else 0


def recent_events(limit: int = 20) -> list[tuple]:
    with _connect() as conn:
        return conn.execute(
            "SELECT event_type, detail, created_at FROM learning_events "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
