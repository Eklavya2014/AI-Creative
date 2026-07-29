"""
The ingestion pipeline: one function that takes a raw file on disk all the
way to "the system has learned something from it":

    file on disk
        -> extract text (extractors.py)
        -> save clean text to data/processed/ (audit trail)
        -> append to the flat training corpus
        -> feed through the grammar extractor (statistical grammar patterns)
        -> mark as ingested in the state DB (so we never redo this)

This is the function both the one-shot `ingest` CLI command and the
long-running `watch` loop call per file.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from pattern_learner.config import CORPUS_FILE, INGEST, PROCESSED_DIR
from pattern_learner.ingestion import state
from pattern_learner.ingestion.extractors import ExtractionError, extract_text

logger = logging.getLogger("pattern_learner.pipeline")


@dataclass
class IngestResult:
    path: Path
    skipped: bool
    chars_added: int = 0
    error: str | None = None


def discover_files(folder: Path) -> list[Path]:
    exts = INGEST.supported_extensions
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def ingest_file(path: Path, run_grammar: bool = True,
                 run_comprehension: bool = True) -> IngestResult:
    file_hash = state.hash_file(path)
    if state.is_ingested(file_hash):
        return IngestResult(path=path, skipped=True)

    try:
        text = extract_text(path)
    except ExtractionError as exc:
        logger.warning("extraction failed for %s: %s", path, exc)
        state.mark_ingested(file_hash, path, 0, status="error")
        state.log_event("extraction_error", f"{path.name}: {exc}")
        return IngestResult(path=path, skipped=False, error=str(exc))

    # 1. Audit-trail copy of the cleaned plain text.
    processed_path = PROCESSED_DIR / (path.stem + ".txt")
    processed_path.write_text(text, encoding="utf-8")

    # 2. Append to the flat training corpus with a document separator.
    with open(CORPUS_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n\n<|doc:{path.name}|>\n\n")
        f.write(text)

    # 3. Feed the grammar knowledge base (how English is built).
    if run_grammar:
        from pattern_learner.grammar.extractor import learn_from_text
        learn_from_text(text, source=path.name)

    # 4. Feed the comprehension knowledge base (what the document says).
    if run_comprehension:
        from pattern_learner.comprehension.extractor import learn_from_text as learn_facts
        learn_facts(text, source=path.name)

    state.mark_ingested(file_hash, path, len(text))
    state.log_event("ingested", f"{path.name}: {len(text)} chars")
    logger.info("ingested %s (%d chars)", path.name, len(text))
    return IngestResult(path=path, skipped=False, chars_added=len(text))


def ingest_folder(folder: Path, run_grammar: bool = True,
                   run_comprehension: bool = True) -> list[IngestResult]:
    results = []
    for path in discover_files(folder):
        results.append(ingest_file(path, run_grammar=run_grammar,
                                    run_comprehension=run_comprehension))
    return results
