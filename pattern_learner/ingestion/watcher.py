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
"""
from __future__ import annotations

import logging
import time

from pattern_learner.config import INCOMING_DIR, INGEST
from pattern_learner.ingestion import state
from pattern_learner.ingestion.pipeline import ingest_file, discover_files

logger = logging.getLogger("pattern_learner.watcher")


def run_watch_loop(on_batch_ingested=None, max_iterations: int | None = None) -> None:
    """
    Poll INCOMING_DIR forever (or `max_iterations` times, for tests).

    `on_batch_ingested(new_doc_count)` is called after each poll in which at
    least one new file was successfully ingested -- the CLI wires this up to
    "retrain the tokenizer / continue training the model every N docs".
    """
    logger.info("watching %s every %.1fs", INCOMING_DIR, INGEST.poll_interval_seconds)
    iterations = 0
    while max_iterations is None or iterations < max_iterations:
        new_count = 0
        for path in discover_files(INCOMING_DIR):
            file_hash = state.hash_file(path)
            if state.is_ingested(file_hash):
                continue
            result = ingest_file(path)
            if not result.skipped and result.error is None:
                new_count += 1

        if new_count and on_batch_ingested is not None:
            on_batch_ingested(new_count)

        iterations += 1
        if max_iterations is None or iterations < max_iterations:
            time.sleep(INGEST.poll_interval_seconds)
