"""
Bulk-fetch factual reference text from Wikipedia into data/incoming/.

Why this exists: a language model memorizes rather than generalizes when it
has far more parameters than training tokens. The corpus needs to be large
enough, and varied enough, that storing it verbatim is no longer the
cheapest thing the model can do.

Everything fetched is non-fiction reference prose, per the project's
requirement that nothing be fictional or hypothetical.

Politeness: titles are requested in batches of 20 (the API's extract
limit), with a descriptive User-Agent and a pause between requests, and
retries back off on HTTP 429.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "PatternLearner/1.0 (local educational corpus building; non-commercial)"
}
OUT_DIR = Path(__file__).parent / "data" / "incoming"

# Broad, factual hub articles. Their outbound links give a wide spread of
# mainstream reference topics without needing a hand-written list of
# thousands of titles.
HUB_ARTICLES = [
    "Science", "History", "Technology", "Geography", "Mathematics",
    "Biology", "Physics", "Chemistry", "Astronomy", "Geology",
    "Medicine", "Engineering", "Agriculture", "Economics", "Architecture",
    "Human body", "Earth", "Climate", "Ocean", "Weather",
    "Ancient history", "Middle Ages", "Renaissance", "Industrial Revolution",
    "Computer science", "Electricity", "Energy", "Transport", "Language",
    "Evolution", "Genetics", "Ecology", "Nutrition", "Anatomy",
    "Mineral", "Plant", "Animal", "Bird", "Insect", "Mammal",
    "Solar System", "Star", "Galaxy", "Physics of the atom", "Materials science",
]

SECTION_CUTOFF = re.compile(
    r"\n==\s*(See also|References|External links|Notes|Further reading|Bibliography|"
    r"Citations|Sources|Footnotes)\s*==\n"
)


def api_get(params: dict, max_retries: int = 5) -> dict:
    params = {**params, "format": "json", "formatversion": "2"}
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                wait = 5 * (attempt + 1)
                print(f"    rate limited, waiting {wait}s", flush=True)
                time.sleep(wait)
                continue
            raise
        except Exception as exc:
            wait = 3 * (attempt + 1)
            print(f"    error {exc}, retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"giving up after {max_retries} attempts: {url}")


def collect_titles(hubs: list[str], per_hub: int = 60) -> list[str]:
    """Gather article titles from the outbound links of each hub article."""
    titles: list[str] = []
    seen: set[str] = set()
    for hub in hubs:
        try:
            data = api_get({
                "action": "query", "titles": hub, "prop": "links",
                "plnamespace": "0", "pllimit": str(per_hub),
            })
        except Exception as exc:
            print(f"  ! hub {hub}: {exc}", flush=True)
            continue
        for page in data.get("query", {}).get("pages", []):
            for link in page.get("links", []):
                title = link["title"]
                # Skip list/index pages: they are mostly link tables, not prose.
                if title.startswith(("List of", "Index of", "Outline of", "Timeline of")):
                    continue
                if title not in seen:
                    seen.add(title)
                    titles.append(title)
        print(f"  {hub}: total unique titles now {len(titles)}", flush=True)
        time.sleep(0.5)
    return titles


def fetch_extracts(titles: list[str], min_chars: int = 4000,
                    target_bytes: int = 40_000_000, delay: float = 1.2) -> int:
    """Fetch plain-text extracts and write one file per article.

    One title per request, deliberately. Asking for several titles at once
    makes the API return only a truncated lead section per page, which
    yields a few kilobytes instead of the tens of kilobytes a full article
    provides -- the opposite of what a corpus-building script needs.
    """
    written = 0
    total_chars = 0
    for idx, title in enumerate(titles, 1):
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_").lower()[:80]
        path = OUT_DIR / f"wiki_{slug}.txt"
        if path.exists():
            continue  # resumable: never refetch what is already on disk

        try:
            data = api_get({
                "action": "query", "prop": "extracts", "explaintext": "1",
                "redirects": "1", "titles": title,
            })
        except Exception as exc:
            print(f"  ! {title}: {exc}", flush=True)
            continue

        for page in data.get("query", {}).get("pages", []):
            text = SECTION_CUTOFF.split(page.get("extract", "") or "")[0].strip()
            # Short extracts are stubs or disambiguation pages: mostly
            # boilerplate that dilutes the corpus rather than enriching it.
            if len(text) < min_chars:
                continue
            header = (
                f'Source: Wikipedia article "{page.get("title", title)}" (CC BY-SA 4.0, '
                f'https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(" ", "_"))})\n\n'
            )
            path.write_text(header + text, encoding="utf-8")
            written += 1
            total_chars += len(text)

        if idx % 25 == 0:
            print(f"  {idx}/{len(titles)} titles processed, {written} written, "
                  f"{total_chars / 1e6:.1f} MB", flush=True)
        if total_chars >= target_bytes:
            print(f"  reached target of {target_bytes / 1e6:.0f} MB", flush=True)
            break
        time.sleep(delay)
    return written


def main() -> None:
    target_mb = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Collecting article titles ===", flush=True)
    titles = collect_titles(HUB_ARTICLES)
    print(f"collected {len(titles)} candidate titles\n", flush=True)

    print("=== Fetching article text ===", flush=True)
    written = fetch_extracts(titles, target_bytes=int(target_mb * 1e6))

    size_mb = sum(f.stat().st_size for f in OUT_DIR.glob("*.txt")) / 1e6
    print(f"\n=== Done: {written} new articles, corpus folder now {size_mb:.1f} MB "
          f"(target was {target_mb} MB) ===", flush=True)


if __name__ == "__main__":
    main()
