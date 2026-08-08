"""
Long-running folder watcher: this is the "keeps reading from a folder"
piece. It polls data/incoming/ for new or changed files, ingests them
(text extraction -> corpus -> grammar DB), and periodically triggers
tokenizer/model retraining so the pattern learner actually incorporates
what it just read.

Polling (rather than OS file-system events) is used deliberately: it is
trivially correct across every filesystem (including network/container
mounts where inotify is unreliable), and 5-second latency is irrelevant for
a background learner.

The cost of polling is the per-poll scan, so that scan is kept cheap:

  * `state.known_hashes()` pulls the already-ingested set once per poll
    instead of running a SELECT per file,
  * hashes come from `state.hash_file`'s (size, mtime) memo, so a folder of
    unchanged files is re-scanned with stat() calls rather than by re-reading
    every byte -- which is what made the old loop's cost scale with total
    folder size on every single tick,
  * new files go through `ingest_paths` as one batch, so extraction is
    parallel and the corpus file is opened once.
"""
from __future__ import annotations

import logging
import time

from pattern_learner.config import INCOMING_DIR, INGEST
from pattern_learner.ingestion import state
from pattern_learner.ingestion.pipeline import discover_files, ingest_paths

logger = logging.getLogger("pattern_learner.watcher")


def _settled(path, min_age: float) -> bool:
    """True if the file hasn't been touched for `min_age` seconds.

    Guards against ingesting a file that's still being copied in -- half a
    PDF extracts as garbage, and because dedup is content-hashed the partial
    version would be recorded under a hash that never matches the finished
    file, so the complete document would be ingested a second time.
    """
    if min_age <= 0:
        return True
    try:
        return (time.time() - path.stat().st_mtime) >= min_age
    except OSError:
        return False


def run_watch_loop(on_batch_ingested=None, max_iterations: int | None = None) -> None:
    """
    Poll INCOMING_DIR forever (or `max_iterations` times, for tests).

    `on_batch_ingested(new_doc_count)` is called after each poll in which at
    least one new file was successfully ingested -- the CLI wires this up to
    "retrain the tokenizer / continue training the model every N docs".
    """
    logger.info("watching %s every %.1fs", INCOMING_DIR, INGEST.poll_interval_seconds)
    min_age = getattr(INGEST, "min_file_age_seconds", 0.0)
    iterations = 0

    while max_iterations is None or iterations < max_iterations:
        candidates = [p for p in discover_files(INCOMING_DIR) if _settled(p, min_age)]
        new_count = 0
        if candidates:
            known = state.known_hashes()
            results = ingest_paths(candidates, known=known)
            new_count = sum(1 for r in results if not r.skipped and r.error is None)

        if new_count and on_batch_ingested is not None:
            on_batch_ingested(new_count)

        iterations += 1
        if max_iterations is None or iterations < max_iterations:
            time.sleep(INGEST.poll_interval_seconds)
