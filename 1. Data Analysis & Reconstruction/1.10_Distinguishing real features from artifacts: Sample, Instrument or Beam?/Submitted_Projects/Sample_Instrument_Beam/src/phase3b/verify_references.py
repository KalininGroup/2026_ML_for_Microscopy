"""Verify the bibliography against authoritative sources and enforce the 2022-2026 publication window.

Usage::

    python -m src.phase3b.verify_references

Reads ``docs/references/references.json``. For every DOI it retrieves Crossref metadata (title, authors,
venue, volume, pages, online/print/posted dates, record type) and checks that ``https://doi.org/<DOI>``
resolves. Non-DOI items are checked against their official URL (or PyPI for software releases).
A reference passes only if the title matches and the earliest public date lies in
[2022-01-01, 2026-12-18]. Output: ``docs/references/verified_references.json``. A generic User-Agent is
used and no personal information is sent.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

from src.phase3b.config import ROOT

REFS = ROOT / "docs" / "references" / "references.json"
OUT = ROOT / "docs" / "references" / "verified_references.json"
UA = {"User-Agent": "tem-hackathon-reference-check/1.0"}
WINDOW = (dt.date(2022, 1, 1), dt.date(2026, 12, 18))


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", re.sub(r"<[^>]+>", "", text)).lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _get(url: str, method: str = "GET") -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=UA, method=method)
    try:
        with urllib.request.urlopen(req, timeout=40) as resp:
            return resp.status, resp.read() if method == "GET" else b""
    except urllib.error.HTTPError as exc:
        return exc.code, b""


def _date(parts: dict | None) -> str | None:
    if not parts:
        return None
    p = parts["date-parts"][0] + [1, 1]
    return dt.date(p[0], p[1], p[2]).isoformat() if len(parts["date-parts"][0]) == 3 else "-".join(
        f"{x:02d}" if i else str(x) for i, x in enumerate(parts["date-parts"][0]))


def _first_date(*dates: str | None) -> dt.date | None:
    full = []
    for d in dates:
        if d:
            p = [int(x) for x in d.split("-")] + [1, 1]
            full.append(dt.date(p[0], p[1], p[2]))
    return min(full) if full else None


def crossref(doi: str) -> dict:
    status, body = _get("https://api.crossref.org/works/" + urllib.parse.quote(doi))
    if status != 200:
        return {"crossref_status": status}
    m = json.loads(body)["message"]
    online, printed, posted = _date(m.get("published-online")), _date(m.get("published-print")), _date(m.get("posted"))
    issued = _date(m.get("issued"))
    first = _first_date(online, printed, posted) or _first_date(issued)
    rtype = m.get("type")
    return {
        "crossref_status": 200,
        "title": re.sub(r"<[^>]+>", "", (m.get("title") or [""])[0]),
        "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip() or a.get("name", "") for a in m.get("author", [])],
        "journal": (m.get("container-title") or [""])[0],
        "volume": m.get("volume"), "issue": m.get("issue"),
        "pages": m.get("page") or m.get("article-number"),
        "published_online": online, "published_print": printed, "posted": posted, "issued": issued,
        "first_public_date": first.isoformat() if first else None,
        "year": int(issued.split("-")[0]) if issued else None,
        "crossref_type": rtype,
        "status": "Preprint" if rtype == "posted-content" else ("Peer reviewed" if rtype == "journal-article" else rtype),
        "doi": m.get("DOI"),
    }


def main() -> None:
    refs = json.loads(REFS.read_text(encoding="utf-8"))
    records, failures = [], []
    for ref in refs:
        rec = {"key": ref["key"], "theme": ref["theme"]}
        if "doi" in ref:
            rec.update(crossref(ref["doi"]))
            code, _ = _get("https://doi.org/" + ref["doi"], method="HEAD")
            rec["doi_url"] = "https://doi.org/" + ref["doi"]
            rec["doi_resolution_status"] = code
            rec["doi_resolves"] = code < 400 or code in (403, 405)  # some publishers refuse HEAD from scripts
            rec["title_matches"] = rec.get("crossref_status") == 200 and _norm(ref["expect_title"]) in _norm(rec["title"])
            first = rec.get("first_public_date")
        elif "pypi" in ref:
            code, body = _get(f"https://pypi.org/pypi/{ref['pypi']}/{ref['version']}/json")
            info = json.loads(body) if code == 200 else {}
            upload = (info.get("urls") or [{}])[0].get("upload_time", "")[:10] or None
            rec.update({"url": ref["url"], "citation": ref["citation"], "title": f"{ref['pypi']} {ref['version']}",
                        "status": ref["status"], "first_public_date": upload, "year": int(upload[:4]) if upload else None,
                        "source_status": code, "title_matches": code == 200})
            first = upload
        else:
            code, body = _get(ref["url"])
            rec.update({"url": ref["url"], "citation": ref["citation"], "title": ref["expect_title"],
                        "status": ref["status"], "first_public_date": ref["date"], "year": int(ref["date"][:4]),
                        "source_status": code, "title_matches": code == 200 and _norm(ref["expect_title"]) in _norm(body.decode("utf-8", "ignore"))})
            first = ref["date"]
        in_window = bool(first) and WINDOW[0] <= dt.date.fromisoformat(first) <= WINDOW[1]
        rec["in_2022_2026_window"] = in_window
        rec["verified"] = bool(rec["title_matches"] and in_window and rec.get("doi_resolves", True))
        (records if rec["verified"] else failures).append(rec)
        print(f"{'OK  ' if rec['verified'] else 'FAIL'} {ref['key']:20s} {rec.get('first_public_date')} "
              f"{rec.get('status')!s:14s} {rec.get('title', '')[:70]}")
    OUT.write_text(json.dumps(records + failures, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(records)}/{len(refs)} references verified; window {WINDOW[0]} to {WINDOW[1]}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
