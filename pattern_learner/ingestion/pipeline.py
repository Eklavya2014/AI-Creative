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

Batch ingestion (`ingest_folder`) does the same work, but arranges it so the
expensive parts overlap:

  * every file is hashed once and the whole folder is checked against the
    state DB in a single query, instead of a hash + a query per file (the
    watcher used to hash each file twice per poll -- once to decide whether
    to skip it, and again inside ingest_file),
  * text extraction runs across a process pool. PDF parsing is CPU-bound
    and completely independent per file, so this is close to linear in
    cores. It only kicks in when there's real work to spread (several
    files, at least one of them a PDF) because process startup costs more
    than it saves on a couple of small text files,
  * the corpus file is opened once for the whole batch rather than once per
    document.
"""
from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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


def _extract_for_pool(path_str: str) -> tuple[str, str | None, str | None]:
    """Process-pool entry point: (path, text, error). Must be module level
    and picklable, hence the string in/out rather than Path/exception."""
    try:
        return path_str, extract_text(Path(path_str)), None
    except ExtractionError as exc:
        return path_str, None, str(exc)
    except Exception as exc:  # a worker crash must not kill the whole batch
        return path_str, None, f"{type(exc).__name__}: {exc}"


# Spawning a pool costs roughly half a second on macOS (measured), while
# extracting a .txt file is ~0.25ms. Only PDFs are expensive enough per file
# to earn that back, and it takes a few of them to do it.
_MIN_PDFS_FOR_POOL = 4


def _resolve_workers(paths: list[Path], workers: int | None) -> int:
    if workers is None:
        workers = getattr(INGEST, "extract_workers", 0) or (os.cpu_count() or 1)
    if workers < 2:
        return 1
    n_pdfs = sum(1 for p in paths if p.suffix.lower() == ".pdf")
    if n_pdfs < _MIN_PDFS_FOR_POOL:
        return 1
    return min(workers, len(paths))


def _extract_many(paths: list[Path], workers: int | None = None) -> dict[Path, tuple[str | None, str | None]]:
    """Extract text from several files, in parallel when it's worth it.
    Returns {path: (text, error)}."""
    n = _resolve_workers(paths, workers)
    if n == 1:
        out = {}
        for p in paths:
            _, text, err = _extract_for_pool(str(p))
            out[p] = (text, err)
        return out

    out = {}
    try:
        with ProcessPoolExecutor(max_workers=n) as pool:
            for path_str, text, err in pool.map(_extract_for_pool, [str(p) for p in paths]):
                out[Path(path_str)] = (text, err)
    except Exception as exc:
        # Sandboxes and some frozen environments can't fork/spawn. Falling
        # back keeps ingestion working rather than failing the whole batch.
        logger.warning("parallel extraction unavailable (%s); falling back to serial", exc)
        return _extract_many(paths, workers=1)
    return out


def _hash_many(paths: list[Path]) -> dict[Path, str]:
    """Hash files concurrently. hashlib releases the GIL around its digest
    loop, so threads genuinely overlap here and there's no pickling cost."""
    if len(paths) < 4:
        return {p: state.hash_file(p) for p in paths}
    with ThreadPoolExecutor(max_workers=min(8, len(paths))) as pool:
        return dict(zip(paths, pool.map(state.hash_file, paths)))


def _record(path: Path, text: str, corpus_handle, run_grammar: bool,
             run_comprehension: bool = True) -> None:
    """Everything after extraction: audit copy, corpus append, knowledge bases."""
    processed_path = PROCESSED_DIR / (path.stem + ".txt")
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    processed_path.write_text(text, encoding="utf-8")

    corpus_handle.write(f"\n\n<|doc:{path.name}|>\n\n")
    corpus_handle.write(text)

    # Feed the grammar knowledge base (how English is built).
    if run_grammar:
        from pattern_learner.grammar.extractor import learn_from_text
        learn_from_text(text, source=path.name)

    # Feed the comprehension knowledge base (what the document says).
    if run_comprehension:
        from pattern_learner.comprehension.extractor import learn_from_text as learn_facts
        learn_facts(text, source=path.name)


def ingest_file(path: Path, run_grammar: bool = True, file_hash: str | None = None,
                 run_comprehension: bool = True) -> IngestResult:
    """Ingest a single file. `file_hash` lets a caller that has already
    hashed the file (the watch loop) skip re-reading it."""
    file_hash = file_hash if file_hash is not None else state.hash_file(path)
    if state.is_ingested(file_hash):
        return IngestResult(path=path, skipped=True)

    try:
        text = extract_text(path)
    except ExtractionError as exc:
        logger.warning("extraction failed for %s: %s", path, exc)
        state.mark_ingested(file_hash, path, 0, status="error")
        state.log_event("extraction_error", f"{path.name}: {exc}")
        return IngestResult(path=path, skipped=False, error=str(exc))

    CORPUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_FILE, "a", encoding="utf-8") as f:
        _record(path, text, f, run_grammar, run_comprehension)

    state.mark_ingested(file_hash, path, len(text))
    state.log_event("ingested", f"{path.name}: {len(text)} chars")
    logger.info("ingested %s (%d chars)", path.name, len(text))
    return IngestResult(path=path, skipped=False, chars_added=len(text))


def ingest_paths(paths: list[Path], run_grammar: bool = True,
                  workers: int | None = None,
                  known: set[str] | None = None,
                  run_comprehension: bool = True) -> list[IngestResult]:
    """Batch-ingest an explicit list of files. See the module docstring for
    why this is not just a loop over `ingest_file`."""
    if not paths:
        return []

    hashes = _hash_many(paths)
    known = known if known is not None else state.known_hashes()

    results: list[IngestResult] = []
    todo: list[Path] = []
    for path in paths:
        if hashes[path] in known:
            results.append(IngestResult(path=path, skipped=True))
        else:
            todo.append(path)

    if not todo:
        return results

    extracted = _extract_many(todo, workers=workers)

    events: list[tuple[str, str]] = []
    CORPUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_FILE, "a", encoding="utf-8") as corpus:
        for path in todo:
            text, err = extracted.get(path, (None, "not extracted"))
            if err is not None or text is None:
                logger.warning("extraction failed for %s: %s", path, err)
                state.mark_ingested(hashes[path], path, 0, status="error")
                events.append(("extraction_error", f"{path.name}: {err}"))
                results.append(IngestResult(path=path, skipped=False, error=err))
                continue

            _record(path, text, corpus, run_grammar, run_comprehension)
            state.mark_ingested(hashes[path], path, len(text))
            events.append(("ingested", f"{path.name}: {len(text)} chars"))
            logger.info("ingested %s (%d chars)", path.name, len(text))
            results.append(IngestResult(path=path, skipped=False, chars_added=len(text)))

    state.log_events(events)
    return results


def ingest_folder(folder: Path, run_grammar: bool = True,
                   workers: int | None = None,
                   run_comprehension: bool = True) -> list[IngestResult]:
    return ingest_paths(discover_files(folder), run_grammar=run_grammar,
                         workers=workers, run_comprehension=run_comprehension)
