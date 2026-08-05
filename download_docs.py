"""
Fetch factual Wikipedia articles on a fixed topic list into data/incoming/.

Everything fetched is non-fiction reference prose, per the project's
requirement that the corpus contain nothing fictional. This script
previously also pulled novels from Project Gutenberg; those were removed
because they contradicted that requirement. For non-fiction books, see
fetch_gutenberg.py.

Articles already present in data/incoming/ are skipped, so re-running this
only fills in what is missing.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).parent / 'data' / 'incoming'
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    'User-Agent': 'PatternLearner/1.0 (educational corpus build; non-commercial)',
}

SECTION_CUTOFF = re.compile(
    r'\n==\s*(See also|References|External links|Notes|Further reading|Bibliography|Citations|Sources|Footnotes)\s*==\n'
)

WIKIPEDIA_TITLES = [
    'Biology', 'Physics', 'Chemistry', 'Ecology', 'Nutrition', 'Climate change', 'Photosynthesis',
    'Neuroscience', 'Economics', 'Supply chain', 'Agriculture', 'Electricity', 'Computer science',
    'Machine learning', 'Immunology', 'Mental health', 'Sustainable agriculture', 'Transportation',
    'Global warming', 'Renewable energy', 'Oceanography', 'Geology', 'Genetics', 'Medicine'
]

def fetch_wikipedia(title: str) -> str | None:
    params = {
        'action': 'query',
        'prop': 'extracts',
        'explaintext': '1',
        'redirects': '1',
        'titles': title,
        'format': 'json',
        'formatversion': '2',
    }
    url = 'https://en.wikipedia.org/w/api.php?' + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)
    pages = data.get('query', {}).get('pages', [])
    if not pages:
        return None
    text = SECTION_CUTOFF.split(pages[0].get('extract', '') or '')[0].strip()
    if len(text) < 4000:
        return None
    return text


written = 0
for title in WIKIPEDIA_TITLES:
    slug = re.sub(r'[^a-zA-Z0-9]+', '_', title).strip('_').lower()[:80]
    path = OUT_DIR / f'wikipedia_{slug}.txt'
    if path.exists():
        continue
    try:
        text = fetch_wikipedia(title)
    except Exception as exc:
        print(f'wiki failed: {title}: {exc}')
        continue
    if not text:
        continue
    header = f'Source: Wikipedia article "{title}" (CC BY-SA 4.0, https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(" ", "_"))})\n\n'
    path.write_text(header + text, encoding='utf-8')
    written += 1
    print(f'wrote {path.name} ({len(text)} chars)')
    time.sleep(1.2)

print(f'added {written} documents to {OUT_DIR}')
