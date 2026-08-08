"""
Fetches a starter corpus of plain, factual English into data/incoming/.

Source: **Simple English Wikipedia** (simple.wikipedia.org), via the
MediaWiki API. It is the right source for this system for three reasons:

  * *Simple words by policy.* Simple English Wikipedia's editorial rules ask
    for short sentences and a basic vocabulary (roughly the BE1500 word
    list). That is exactly the register a few-million-parameter model has
    any hope of learning -- ordinary Wikipedia's prose is far too dense.
  * *Non-fiction by construction.* Every title in TOPICS below is a concrete
    encyclopaedic subject: animals, materials, weather, the body, tools,
    everyday objects. Nothing narrative, nothing invented, so the model
    isn't learning statements that are false outside a story.
  * *Freely licensed.* Text is CC BY-SA 4.0, so it can sit in a repo and be
    redistributed with attribution. Each file records its source URL and
    licence in a header comment.

The fetcher is deliberately polite: one request at a time with a delay, a
descriptive User-Agent, and resumable output (already-downloaded titles are
skipped unless --force).

    python -m pattern_learner.cli fetch                 # default topic set
    python -m pattern_learner.cli fetch --limit 20      # just the first 20
    python -m pattern_learner.cli fetch --clean         # wipe data/incoming first
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from pattern_learner.config import INCOMING_DIR

logger = logging.getLogger("pattern_learner.fetch")

API = "https://simple.wikipedia.org/w/api.php"
USER_AGENT = (
    "pattern-learner-corpus-fetcher/1.0 "
    "(educational language-model training corpus; contact: local user)"
)
LICENSE_NOTE = "Text from Simple English Wikipedia, licensed CC BY-SA 4.0."

# Concrete, factual, everyday subjects. Grouped only for readability -- the
# grouping has no effect on the fetch. Deliberately excludes people, events,
# politics, religion and anything narrative: the goal is plain descriptive
# prose about things that are simply true.
TOPICS: list[str] = [
    # --- animals and plants ---
    "Dog", "Cat", "Horse", "Cow", "Sheep", "Elephant", "Lion", "Tiger", "Bear",
    "Rabbit", "Mouse", "Bird", "Eagle", "Owl", "Penguin", "Fish", "Shark",
    "Whale", "Dolphin", "Frog", "Snake", "Turtle", "Spider", "Bee", "Ant",
    "Butterfly", "Tree", "Flower", "Grass", "Leaf", "Seed", "Root", "Fruit",
    "Vegetable", "Mushroom",
    # --- earth, weather, geography ---
    "Water", "Air", "Fire", "Soil", "Rock", "Sand", "Ice", "Snow", "Rain",
    "Wind", "Cloud", "Storm", "Weather", "Season", "Climate", "Ocean", "Sea",
    "River", "Lake", "Mountain", "Valley", "Desert", "Forest", "Island",
    "Volcano", "Earthquake", "Continent", "Map",
    # --- space ---
    "Sun", "Moon", "Star", "Planet", "Earth", "Sky", "Gravity", "Space",
    # --- science and materials ---
    "Atom", "Molecule", "Energy", "Light", "Sound", "Heat", "Electricity",
    "Magnet", "Metal", "Iron", "Gold", "Wood", "Glass", "Plastic", "Paper",
    "Gas", "Liquid", "Solid", "Chemistry", "Physics", "Biology", "Science",
    "Temperature", "Weight", "Speed",
    # --- the body and health ---
    "Human body", "Heart", "Brain", "Lung", "Bone", "Muscle", "Blood", "Skin",
    "Eye", "Ear", "Nose", "Tooth", "Hand", "Foot", "Hair", "Sleep", "Health",
    "Exercise", "Medicine", "Doctor", "Hospital", "Food", "Bread", "Rice",
    "Milk", "Egg", "Sugar", "Salt", "Cooking",
    # --- everyday objects and places ---
    "House", "Door", "Window", "Chair", "Table", "Bed", "Clock", "Book",
    "Pencil", "Clothing", "Shoe", "Tool", "Machine", "Wheel", "Engine",
    "Bridge", "Road", "Farm", "Garden", "School", "Library", "Market",
    "City", "Village",
    # --- travel and technology ---
    "Car", "Bicycle", "Train", "Bus", "Ship", "Boat", "Airplane", "Computer",
    "Internet", "Telephone", "Radio", "Television", "Camera", "Battery",
    "Robot", "Electricity generation",
    # --- language, number, daily life ---
    "Language", "Alphabet", "Letter (alphabet)", "Word", "Sentence (grammar)",
    "Writing", "Reading", "Grammar", "Number", "Mathematics", "Addition",
    "Subtraction", "Geometry", "Circle", "Square", "Colour", "Music", "Sport",
    "Football", "Game", "Family", "Friendship", "Money", "Work", "Time",
    "Day", "Week", "Month", "Year", "Calendar",
]

# Sections that are link lists or citation apparatus, not prose. Everything
# from the first of these onward is dropped.
_STOP_SECTIONS = {
    "references", "other websites", "related pages", "sources", "notes",
    "further reading", "external links", "bibliography", "see also",
    "footnotes", "citations", "gallery",
}

_RE_HEADING = re.compile(r"^\s*=+\s*(.*?)\s*=+\s*$")
_RE_WHITESPACE = re.compile(r"[ \t]+")


class FetchError(RuntimeError):
    pass


def _api_get(params: dict, max_retries: int = 5) -> dict:
    """GET with exponential backoff on rate limiting and transient errors.

    Wikipedia throttles anonymous clients with HTTP 429, and a burst of
    requests will hit it. Without a retry the whole rest of the run fails --
    so back off and try again rather than giving up on the article. The
    server's Retry-After header wins over our own schedule when present.

    Note that batching titles doesn't avoid this: the extracts API returns
    only one *full* (non-intro) extract per request no matter how many
    titles are asked for, paginating the rest behind `excontinue`.
    """
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    delay = 1.0
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503) or attempt == max_retries - 1:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
            logger.info("rate limited (HTTP %d); waiting %.1fs", exc.code, wait)
            time.sleep(wait)
            delay *= 2
        except (urllib.error.URLError, TimeoutError):
            if attempt == max_retries - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise FetchError("exhausted retries")  # unreachable, keeps type checkers happy


def fetch_article(title: str) -> tuple[str, str] | None:
    """Returns (canonical_title, plain_text), or None if the page is missing."""
    data = _api_get({
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "titles": title,
    })
    pages = data.get("query", {}).get("pages", {})
    if not pages:
        return None
    page = next(iter(pages.values()))
    if "missing" in page or not page.get("extract"):
        return None
    return page["title"], page["extract"]


def clean_article(text: str) -> str:
    """Strip the parts of a wiki extract that aren't plain prose.

    Removes heading lines, cuts everything from the first reference/links
    section, and drops fragments (bare list items, stub lines, tables) that
    would teach the model sentence shapes that aren't sentences.
    """
    out: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue

        heading = _RE_HEADING.match(line)
        if heading:
            if heading.group(1).strip().lower() in _STOP_SECTIONS:
                break
            # Headings are titles, not sentences -- drop them but keep the
            # paragraph break they imply.
            if out and out[-1] != "":
                out.append("")
            continue

        if not _is_prose(line):
            continue

        out.append(_RE_WHITESPACE.sub(" ", line))

    # Normalise blank-line runs into single paragraph breaks.
    paragraphs = [p for p in "\n".join(out).split("\n\n") if p.strip()]
    return "\n\n".join(p.strip() for p in paragraphs).strip()


def _is_prose(line: str) -> bool:
    """Heuristics for 'this is a real sentence, not table/list debris'."""
    if len(line) < 25:
        return False
    if not line[0].isupper():
        return False
    if not line.rstrip().endswith((".", "!", "?")):
        return False
    letters = sum(c.isalpha() or c.isspace() for c in line)
    if letters / len(line) < 0.80:
        return False  # mostly digits/symbols: a table row or coordinate list
    words = line.split()
    if len(words) < 5 or len(words) > 80:
        return False
    return True


def _slugify(title: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").lower()
    return slug or "article"


def fetch_corpus(topics: list[str] | None = None, dest: Path | None = None,
                  limit: int | None = None, delay: float = 0.5,
                  force: bool = False, min_chars: int = 500) -> dict:
    """Download `topics` into `dest` as one .txt per article.

    Returns a summary dict. Articles shorter than `min_chars` after cleaning
    are skipped -- a two-line stub adds noise without adding signal.
    """
    topics = topics if topics is not None else TOPICS
    dest = dest if dest is not None else INCOMING_DIR
    dest.mkdir(parents=True, exist_ok=True)
    if limit is not None:
        topics = topics[:limit]

    written, skipped, missing, failed = [], [], [], []
    total_chars = 0

    for i, title in enumerate(topics, 1):
        out_path = dest / f"{_slugify(title)}.txt"
        if out_path.exists() and not force:
            skipped.append(title)
            continue

        try:
            result = fetch_article(title)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, FetchError) as exc:
            logger.warning("fetch failed for %r: %s", title, exc)
            failed.append(title)
            continue

        if result is None:
            logger.info("no such page: %r", title)
            missing.append(title)
            continue

        canonical, extract = result
        body = clean_article(extract)
        if len(body) < min_chars:
            logger.info("skipping %r: only %d chars of usable prose", canonical, len(body))
            missing.append(title)
            continue

        header = (
            f"{canonical}\n\n"
            f"Source: https://simple.wikipedia.org/wiki/{urllib.parse.quote(canonical.replace(' ', '_'))}\n"
            f"{LICENSE_NOTE}\n\n"
        )
        out_path.write_text(header + body + "\n", encoding="utf-8")
        written.append(canonical)
        total_chars += len(body)
        logger.info("[%d/%d] %s -> %s (%d chars)", i, len(topics), canonical,
                    out_path.name, len(body))
        time.sleep(delay)

    return {
        "written": len(written),
        "skipped_existing": len(skipped),
        "missing_or_too_short": len(missing),
        "failed": len(failed),
        "total_chars": total_chars,
        "dest": str(dest),
        "missing_titles": missing,
        "failed_titles": failed,
    }


def clear_incoming(dest: Path | None = None) -> int:
    """Delete every ingestible file in the incoming folder (keeps .gitkeep)."""
    dest = dest if dest is not None else INCOMING_DIR
    removed = 0
    for path in dest.iterdir():
        if path.is_file() and path.name != ".gitkeep":
            path.unlink()
            removed += 1
    return removed
