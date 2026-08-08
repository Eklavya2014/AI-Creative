"""
Tracks which files in the incoming folder have already been ingested, keyed
by content hash (not filename/mtime) so that renaming a file, or a cloud
sync tool touching its mtime, doesn't trigger a wasteful re-ingest -- and so
that editing a file's content *does* get picked up even if the filename is
unchanged.

Two things keep this cheap in the watch loop, which re-examines every file
in the folder every few seconds:

  * The connection is opened once per database path and reused, with WAL
    journaling -- the previous version reconnected and re-ran the schema on
    every single query.
  * `hash_file` memoises on (path, size, mtime_ns). Hashing is the one
    genuinely expensive part of a poll, and a file whose size and mtime are
    both unchanged since we last hashed it has not changed. The hash is
    still what's stored and compared, so the content-addressed dedup
    guarantees above are unaffected -- this only avoids re-reading bytes we
    have already read.
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from pattern_learner.config import STATE_DB
from pattern_learner.dbschema import apply_schema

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

CREATE INDEX IF NOT EXISTS idx_ingested_status ON ingested_files (status);
"""

# 1MB read blocks: large enough that syscall overhead is negligible, small
# enough not to matter for memory on a big PDF.
_HASH_BLOCK = 1 << 20

_connections: dict[str, sqlite3.Connection] = {}
_lock = threading.Lock()

# (path, size, mtime_ns) -> sha256. Bounded so a folder with a very large
# number of files can't grow this without limit.
_hash_cache: dict[tuple[str, int, int], str] = {}
_HASH_CACHE_MAX = 4096


def hash_file(path: Path, use_cache: bool = True) -> str:
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if use_cache:
        cached = _hash_cache.get(key)
        if cached is not None:
            return cached

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_HASH_BLOCK), b""):
            h.update(chunk)
    digest = h.hexdigest()

    if use_cache:
        if len(_hash_cache) >= _HASH_CACHE_MAX:
            _hash_cache.clear()
        _hash_cache[key] = digest
    return digest


def _open(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    apply_schema(conn, SCHEMA)
    conn.commit()
    return conn


def _get_conn() -> sqlite3.Connection:
    # STATE_DB is read from the module global on each call so tests can
    # monkeypatch it at a temp path.
    key = str(STATE_DB)
    with _lock:
        conn = _connections.get(key)
        if conn is None:
            conn = _open(Path(STATE_DB))
            _connections[key] = conn
        return conn


def close_all() -> None:
    with _lock:
        for conn in _connections.values():
            try:
                conn.commit()
            finally:
                conn.close()
        _connections.clear()


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    conn = _get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def is_ingested(file_hash: str) -> bool:
    with _connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM ingested_files WHERE file_hash = ? AND status = 'ok'", (file_hash,)
        ).fetchone()
        return row is not None


def known_hashes(status: str = "ok") -> set[str]:
    """Every hash already recorded, in one query.

    The watch loop uses this to decide what's new: one round trip per poll
    instead of one per file in the folder.
    """
    with _connect() as conn:
        return {
            row[0]
            for row in conn.execute(
                "SELECT file_hash FROM ingested_files WHERE status = ?", (status,)
            )
        }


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


def log_events(events: list[tuple[str, str]]) -> None:
    """Batch form of log_event -- one transaction for a whole ingest batch."""
    if not events:
        return
    now = time.time()
    with _connect() as conn:
        conn.executemany(
            "INSERT INTO learning_events (event_type, detail, created_at) VALUES (?, ?, ?)",
            [(t, d, now) for t, d in events],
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
