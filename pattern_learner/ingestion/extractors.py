"""
Text extraction for the ingestion pipeline.

Turns a PDF or plain-text file into clean, normalized text. PDFs are messy
(hyphenated line breaks, page headers, repeated whitespace) so we do a
modest amount of cleanup rather than handing raw extraction straight to the
tokenizer.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger("pattern_learner.extractors")


class ExtractionError(RuntimeError):
    pass


# Compiled once at import rather than re-parsed on every call. `re` does
# cache compiled patterns, but the cache lookup is per-call overhead on a
# function that runs over every megabyte of every ingested document.
_RE_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_RE_SOFT_NEWLINE = re.compile(r"(?<!\n)\n(?!\n)")
_RE_SPACES = re.compile(r"[ \t]+")
_RE_BLANK_RUN = re.compile(r"\n{3,}")


def _clean_text(text: str) -> str:
    # Rejoin words split across a line break by a hyphen: "exam-\nple" -> "example"
    text = _RE_HYPHEN_BREAK.sub(r"\1\2", text)
    # Collapse single newlines (mid-paragraph wraps) into spaces, but keep
    # paragraph breaks (blank lines) intact.
    text = _RE_SOFT_NEWLINE.sub(" ", text)
    # Collapse runs of whitespace.
    text = _RE_SPACES.sub(" ", text)
    text = _RE_BLANK_RUN.sub("\n\n", text)
    return text.strip()


def extract_from_txt(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    return _clean_text(raw)


def extract_from_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise ExtractionError(
            "pypdf is not installed; run `pip install pypdf` to ingest PDFs"
        ) from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ExtractionError(f"could not open PDF {path}: {exc}") from exc

    pages_text = []
    for i, page in enumerate(reader.pages):
        try:
            pages_text.append(page.extract_text() or "")
        except Exception as exc:  # a single bad page shouldn't kill the whole document
            logger.warning("failed to extract page %d of %s: %s", i, path, exc)

    full_text = "\n\n".join(pages_text)
    if not full_text.strip():
        raise ExtractionError(f"no extractable text found in {path} (likely a scanned/image PDF)")
    return _clean_text(full_text)


def extract_text(path: Path) -> str:
    """Dispatch to the right extractor based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_from_pdf(path)
    if suffix in (".txt", ".md"):
        return extract_from_txt(path)
    raise ExtractionError(f"unsupported file type: {suffix}")
