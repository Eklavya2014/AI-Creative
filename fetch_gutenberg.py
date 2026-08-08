"""
Bulk-fetch public-domain non-fiction from Project Gutenberg.

Why a second source: Wikipedia's API rate-limits aggressively enough that
growing the corpus past ~11 MB takes many hours. Gutenberg serves whole
books as single plain-text files, so one polite request yields a few
hundred kilobytes instead of a few tens.

Everything listed below is non-fiction reference prose -- science, history,
biography, philosophy, natural history -- per the project's requirement
that the corpus contain nothing fictional.

Gutenberg's robots.txt disallows only /ebooks/search, which this script
never touches. Requests are serialised with a pause between them, carry a
descriptive User-Agent, and back off on 429.
"""
from __future__ import annotations

import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).parent / "data" / "incoming"
HEADERS = {
    "User-Agent": "PatternLearner/1.0 (local educational corpus building; non-commercial)"
}

# (Gutenberg ebook id, slug) -- public-domain non-fiction.
BOOKS: list[tuple[int, str]] = [
    (1228, "origin_of_species_6th"),
    (2009, "origin_of_species_1st"),
    (944, "voyage_of_the_beagle"),
    (2300, "descent_of_man"),
    (5001, "expression_of_emotions"),
    (14725, "wealth_of_nations_v1"),
    (3300, "wealth_of_nations"),
    (1497, "republic_plato"),
    (6762, "history_of_philosophy"),
    (3207, "leviathan"),
    (4280, "critique_of_pure_reason"),
    (5827, "problems_of_philosophy"),
    (10615, "analysis_of_mind"),
    (37729, "relativity_einstein"),
    (5001, "darwin_emotions"),
    (33283, "principle_of_relativity"),
    (14636, "elements_of_geology"),
    (16920, "outlines_of_chemistry"),
    (28758, "elementary_physics"),
    (21076, "human_anatomy"),
    (23718, "botany_textbook"),
    (29433, "astronomy_with_opera_glass"),
    (28820, "story_of_the_heavens"),
    (17902, "great_astronomers"),
    (20417, "history_of_egypt"),
    (7524, "history_of_rome"),
    (2591, "grimms_household_notes"),
    (10800, "history_of_science_v1"),
    (11928, "history_of_science_v2"),
    (12406, "history_of_science_v3"),
    (1404, "federalist_papers"),
    (147, "common_sense"),
    (3600, "essays_montaigne"),
    (8438, "ethics_aristotle"),
    (2412, "meditations_marcus_aurelius"),
    (16712, "psychology_briefer_course"),
    (57628, "principles_of_psychology"),
    (18269, "man_and_nature"),
    (26839, "geology_textbook"),
    (30155, "physiology_hygiene"),
]

# Gutenberg wraps texts in a licence header/footer; keep only the body.
START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)


def candidate_urls(book_id: int) -> list[str]:
    return [
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
    ]


def fetch(url: str, retries: int = 3) -> str | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code == 429:
                wait = 10 * (attempt + 1)
                print(f"    rate limited, waiting {wait}s", flush=True)
                time.sleep(wait)
                continue
            return None
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


def strip_boilerplate(text: str) -> str:
    m = START.search(text)
    if m:
        text = text[m.end():]
    m = END.search(text)
    if m:
        text = text[: m.start()]
    return text.strip()


def main() -> None:
    target_mb = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = total = 0

    for book_id, slug in BOOKS:
        path = OUT_DIR / f"gutenberg_{slug}.txt"
        if path.exists():
            continue  # resumable

        text = None
        for url in candidate_urls(book_id):
            text = fetch(url)
            if text:
                break
        if not text:
            print(f"  ! {slug}: not retrievable", flush=True)
            continue

        body = strip_boilerplate(text)
        if len(body) < 20_000:
            print(f"  ! {slug}: too short ({len(body)} chars)", flush=True)
            continue

        header = (f"Source: Project Gutenberg ebook #{book_id} (public domain, "
                  f"https://www.gutenberg.org/ebooks/{book_id})\n\n")
        path.write_text(header + body, encoding="utf-8")
        written += 1
        total += len(body)
        print(f"  + {slug}: {len(body):,} chars (running total {total/1e6:.1f} MB)", flush=True)

        if total >= target_mb * 1e6:
            print(f"  reached target of {target_mb} MB", flush=True)
            break
        time.sleep(2.0)

    size = sum(f.stat().st_size for f in OUT_DIR.glob("*.txt")) / 1e6
    print(f"\n=== Done: {written} books added; data/incoming now {size:.1f} MB ===", flush=True)


if __name__ == "__main__":
    main()
