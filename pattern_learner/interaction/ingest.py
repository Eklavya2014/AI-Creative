"""
Ingesting dialogue files: `data/interactions/*.dlg` -> corpus + interaction DB.

This is the interaction-layer sibling of ingestion/pipeline.py, and reuses
its machinery rather than duplicating it:

  - the same content-hash dedup (`ingestion.state`), so re-running is free
    and editing a file re-ingests it,
  - the same append-to-corpus contract, so dialogues land in the very same
    training corpus as prose and the existing training loop picks them up
    with no changes at all,
  - the same batch discipline: parse everything, then write once.

What differs is the middle step. A prose document is cleaned and appended
verbatim; a dialogue file is parsed into conversations, validated against
the format's grammar, recorded structurally in the interaction database,
and only then serialized into the corpus with role tokens.

Validation failures are *not* swallowed. A malformed dialogue file is
recorded as an error and skipped: this data teaches behaviour, and silently
ingesting half of a broken conversation would teach the model to leave
questions unanswered.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pattern_learner.config as config
from pattern_learner.ingestion.pipeline import IngestResult
from pattern_learner.ingestion import state
from pattern_learner.interaction import store
from pattern_learner.interaction.format import (
    DialogueError,
    parse_dialogue,
    serialize_all,
)

logger = logging.getLogger("pattern_learner.interaction.ingest")


def discover_dialogues(folder: Path | None = None) -> list[Path]:
    folder = folder if folder is not None else config.INTERACTIONS_DIR
    if not folder.exists():
        return []
    exts = tuple(getattr(config.INGEST, "dialogue_extensions", (".dlg",)))
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def validate_folder(folder: Path | None = None) -> tuple[list[tuple[Path, int]], list[tuple[Path, str]]]:
    """Lint every dialogue file without ingesting anything.

    Returns (ok, failures) where ok is [(path, n_conversations)] and
    failures is [(path, message)].
    """
    ok: list[tuple[Path, int]] = []
    failures: list[tuple[Path, str]] = []
    for path in discover_dialogues(folder):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
            conversations = list(parse_dialogue(text, source=path.name))
        except DialogueError as exc:
            failures.append((path, str(exc)))
            continue
        if not conversations:
            failures.append((path, "no conversations found"))
            continue
        ok.append((path, len(conversations)))
    return ok, failures


def ingest_dialogue_file(path: Path, file_hash: str | None = None,
                          corpus_handle=None) -> IngestResult:
    """Parse, record and append one dialogue file."""
    file_hash = file_hash if file_hash is not None else state.hash_file(path)
    if state.is_ingested(file_hash):
        return IngestResult(path=path, skipped=True)

    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        conversations = list(parse_dialogue(text, source=path.name))
    except DialogueError as exc:
        logger.warning("invalid dialogue file %s: %s", path.name, exc)
        state.mark_ingested(file_hash, path, 0, status="error")
        state.log_event("dialogue_error", f"{path.name}: {exc}")
        return IngestResult(path=path, skipped=False, error=str(exc))

    if not conversations:
        msg = "no conversations found"
        state.mark_ingested(file_hash, path, 0, status="error")
        state.log_event("dialogue_error", f"{path.name}: {msg}")
        return IngestResult(path=path, skipped=False, error=msg)

    summary = store.learn_from_conversations(conversations, source=path.name)
    serialized = serialize_all(conversations)

    if corpus_handle is not None:
        corpus_handle.write(f"\n\n<|doc:{path.name}|>\n\n")
        corpus_handle.write(serialized)
    else:
        config.CORPUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(config.CORPUS_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n\n<|doc:{path.name}|>\n\n")
            f.write(serialized)

    state.mark_ingested(file_hash, path, len(serialized))
    state.log_event(
        "dialogue_ingested",
        f"{path.name}: {summary['conversations']} conversations, "
        f"{summary['turns']} turns, {summary['exchanges']} exchanges",
    )
    logger.info("ingested dialogue %s (%d conversations, %d turns)",
                path.name, summary["conversations"], summary["turns"])
    return IngestResult(path=path, skipped=False, chars_added=len(serialized))


def ingest_dialogues(folder: Path | None = None) -> list[IngestResult]:
    """Ingest every dialogue file in `folder`, opening the corpus once."""
    paths = discover_dialogues(folder)
    if not paths:
        return []

    known = state.known_hashes()
    hashes = {p: state.hash_file(p) for p in paths}

    results: list[IngestResult] = []
    todo = []
    for path in paths:
        if hashes[path] in known:
            results.append(IngestResult(path=path, skipped=True))
        else:
            todo.append(path)

    if not todo:
        return results

    config.CORPUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(config.CORPUS_FILE, "a", encoding="utf-8") as corpus:
        for path in todo:
            results.append(
                ingest_dialogue_file(path, file_hash=hashes[path], corpus_handle=corpus)
            )
    return results
