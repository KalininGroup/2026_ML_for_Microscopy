"""Paper search for the agent (Semantic Scholar, no key needed; rate-limited, so we cache)."""
import json
import time
from pathlib import Path

import requests

CACHE = Path(__file__).resolve().parents[1] / "logs" / "literature_cache.json"


def search(query, limit=5):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if query in cache:
        return cache[query]
    for attempt in range(4):
        r = requests.get("https://api.semanticscholar.org/graph/v1/paper/search",
                         params={"query": query, "limit": limit, "fields": "title,abstract,year,externalIds"},
                         timeout=30)
        if r.status_code == 429:
            time.sleep(5 * (attempt + 1)); continue
        r.raise_for_status()
        papers = [{"title": p["title"], "year": p.get("year"),
                   "doi": (p.get("externalIds") or {}).get("DOI"),
                   "abstract": (p.get("abstract") or "")[:1200]} for p in r.json().get("data", [])]
        cache[query] = papers
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=1))
        return papers
    return []
