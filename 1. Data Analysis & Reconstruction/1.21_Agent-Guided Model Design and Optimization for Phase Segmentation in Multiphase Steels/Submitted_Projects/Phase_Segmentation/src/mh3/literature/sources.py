"""The open sources: OpenAlex, arXiv, Crossref, Springer Nature open access. No biomedical sources.

Each function returns plain dicts ("records") with the same keys, so a new source is one more function.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import xml.etree.ElementTree as ET

from .net import Net, Reply, SourceError, keys

OPENALEX = "https://api.openalex.org/works"
OPENALEX_CONTENT = "https://content.openalex.org/works/{}.grobid-xml"
ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_PDF = "https://arxiv.org/pdf/{}"
CROSSREF = "https://api.crossref.org/works/{}"
SPRINGER_JATS = "https://api.springernature.com/openaccess/jats"
SPRINGER_PREFIXES = ("10.1007/", "10.1186/", "10.1038/", "10.1140/")

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?", re.I)
_OA_FIELDS = ("id,doi,title,publication_year,primary_location,best_oa_location,locations,cited_by_count,"
              "has_content,is_retracted,abstract_inverted_index,type")
VERSION_RANK = {"publishedVersion": 0, "acceptedVersion": 1, None: 2, "submittedVersion": 3}


def blank_record(**kw) -> dict:
    rec = {"id": None, "openalex": None, "doi": None, "arxiv": None, "title": "", "year": None, "venue": None,
           "cited_by": None, "abstract": "", "has_grobid": False, "oa_version": None, "retracted": False,
           "found_by": []}
    rec.update(kw)
    return rec


# ------------------------------------------------------------------ ids


def normalize_id(raw: str) -> str:
    """openalex:W.., arxiv:NNNN.NNNNN or doi:10.... from the ways a paper can be named."""
    s = (raw or "").strip().strip(".,;")
    low = s.lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi.org/", "doi:"):
        if low.startswith(prefix):
            s, low = s[len(prefix):].strip(), low[len(prefix):].strip()
            break
    if low.startswith("10.48550/arxiv."):
        return "arxiv:" + _ARXIV_ID.search(low).group(1)
    if low.startswith("10."):
        return "doi:" + low
    m = re.fullmatch(r"(?:openalex:|https?://openalex\.org/)?(w\d+)", low)
    if m:
        return "openalex:" + m.group(1).upper()
    if low.startswith("arxiv:") or "arxiv.org/" in low or _ARXIV_ID.fullmatch(low):
        m = _ARXIV_ID.search(low)
        if m:
            return "arxiv:" + m.group(1)
    raise SourceError(f"not a paper id: {raw!r}. Use an id from a search result.")


def paper_key(rec: dict) -> str:
    """Short stable key used in passage ids."""
    if rec.get("openalex"):
        return rec["openalex"]
    if rec.get("arxiv"):
        return "arXiv" + rec["arxiv"]
    return "doi" + re.sub(r"[^A-Za-z0-9.]", "_", rec.get("doi") or "unknown")


# ------------------------------------------------------------------ OpenAlex


def _abstract(inverted: dict | None) -> str:
    if not inverted:
        return ""
    words = sorted((pos, w) for w, positions in inverted.items() for pos in positions)
    return " ".join(w for _, w in words)


def openalex_record(w: dict) -> dict:
    arxiv = None
    for loc in [w.get("best_oa_location") or {}] + list(w.get("locations") or []):
        for url in (loc.get("landing_page_url"), loc.get("pdf_url")):
            if url and "arxiv.org" in url and not arxiv:
                m = _ARXIV_ID.search(url)
                arxiv = m.group(1) if m else None
    doi = (w.get("doi") or "").replace("https://doi.org/", "").lower() or None
    if doi and doi.startswith("10.48550/arxiv.") and not arxiv:
        arxiv = _ARXIV_ID.search(doi).group(1)
    oid = w["id"].rsplit("/", 1)[-1]
    return blank_record(
        id="openalex:" + oid, openalex=oid, doi=doi, arxiv=arxiv,
        title=" ".join((w.get("title") or "").split()), year=w.get("publication_year"),
        venue=((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
        cited_by=w.get("cited_by_count"), abstract=_abstract(w.get("abstract_inverted_index")),
        has_grobid=bool((w.get("has_content") or {}).get("grobid_xml")),
        oa_version=(w.get("best_oa_location") or {}).get("version"),
        retracted=bool(w.get("is_retracted")))


def _openalex_get(net: Net, url: str, params: dict, retries: int | None = None) -> tuple[dict, Reply]:
    k = keys().get("OPENALEX_API_KEY")
    if k:
        params = {**params, "api_key": k}
    reply = net.get(url + "?" + urllib.parse.urlencode(params), retries=retries)
    try:
        return json.loads(reply.body), reply
    except ValueError:
        raise SourceError("OpenAlex answered with something that is not JSON") from None


def _safe_query(q: str) -> str:
    return " ".join(re.sub(r"[,|:!\"]", " ", q).split())


def openalex_search(net: Net, query: str, semantic_n: int, keyword_n: int,
                    keyword_mode: str = "search", semantic_retries: int | None = None,
                    failed: dict | None = None) -> tuple[list[list[dict]], list[Reply], list[str]]:
    """Ranked lists (by meaning, by keywords). Each list fails on its own.

    semantic_retries: retries of the search by meaning (None: settings.retries). failed: if given, gets
    {how: HTTP status or None} for every list that failed, e.g. {"meaning": 429}.

    keyword_mode: "search" uses OpenAlex's plain search=, which also looks in full texts. "title_abstract"
    uses title_and_abstract.search, which needs every word in the title or abstract and returned nothing
    for 6 of 10 realistic queries (Fable review, 17 Dec). "both" asks for both lists (10 more credits).
    "fallback" asks title_and_abstract first and search= only when that finds fewer than 5 papers."""
    safe = _safe_query(query)
    asks = [("meaning", {"search.semantic": query})]
    if keyword_mode in ("title_abstract", "both", "fallback"):
        asks.append(("title and abstract", {"filter": "title_and_abstract.search:" + safe}))
    if keyword_mode in ("search", "both"):
        asks.append(("keywords", {"search": safe}))
    lists, replies, notes = [], [], []

    def ask(how, params):
        n = semantic_n if how == "meaning" else keyword_n
        try:
            data, reply = _openalex_get(net, OPENALEX, {**params, "per_page": n, "select": _OA_FIELDS},
                                        retries=semantic_retries if how == "meaning" else None)
            replies.append(reply)
            recs = [openalex_record(w) for w in data.get("results", [])]
            for r in recs:
                r["found_by"] = [f"OpenAlex ({how})"]
            lists.append(recs)
            return recs
        except SourceError as e:
            notes.append(f"OpenAlex search by {how} failed: {e}")
            if failed is not None:
                failed[how] = getattr(e, "status", None)
            return None

    for how, params in asks:
        got = ask(how, params)
        if keyword_mode == "fallback" and how == "title and abstract" and (got is None or len(got) < 5):
            ask("keywords", {"search": safe})
    return lists, replies, notes


def openalex_work(net: Net, pid: str) -> tuple[dict, Reply]:
    """One work by openalex id, DOI or arXiv id (lookups by id are free)."""
    kind, value = pid.split(":", 1)
    key = {"openalex": value, "doi": "doi:" + value, "arxiv": "doi:10.48550/arxiv." + value}[kind]
    data, reply = _openalex_get(net, f"{OPENALEX}/{urllib.parse.quote(key, safe=':/')}", {"select": _OA_FIELDS})
    return openalex_record(data), reply


def openalex_grobid(net: Net, openalex_id: str) -> Reply:
    url = OPENALEX_CONTENT.format(openalex_id)
    k = keys().get("OPENALEX_API_KEY")
    if not k:
        if net.s.replay:  # the cache is keyed without the key, so a cached copy is served without one
            return net.get(url, max_bytes=20 * 1024 * 1024)
        raise SourceError("the OpenAlex full text needs OPENALEX_API_KEY")
    return net.get(url + "?" + urllib.parse.urlencode({"api_key": k}), max_bytes=20 * 1024 * 1024)


# ------------------------------------------------------------------ arXiv


def _arxiv_records(xml_bytes: bytes) -> list[dict]:
    root = ET.fromstring(xml_bytes)
    out = []
    for e in root.findall(_ATOM + "entry"):
        m = _ARXIV_ID.search(e.findtext(_ATOM + "id") or "")
        if not m:
            continue
        doi = e.findtext("{http://arxiv.org/schemas/atom}doi")
        out.append(blank_record(
            id="arxiv:" + m.group(1), arxiv=m.group(1), doi=doi.lower() if doi else None,
            title=" ".join((e.findtext(_ATOM + "title") or "").split()),
            year=int((e.findtext(_ATOM + "published") or "0")[:4]) or None, venue="arXiv",
            abstract=" ".join((e.findtext(_ATOM + "summary") or "").split()),
            oa_version="submittedVersion", found_by=["arXiv"]))
    return out


# Generic words that make an AND query on arXiv too strict. Plain English and general ML words only,
# nothing about the challenge's topic.
_GENERIC = set("""the and for with from into using use based via of on in to by an a its their this that these new
image images data dataset method methods approach model models network networks learning deep machine analysis
study results result system systems automatic automated framework performance improved improving""".split())


def arxiv_search(net: Net, query: str, n: int) -> list[dict]:
    """arXiv joins terms with AND only, so: the 3 most specific words, then 2 if that finds nothing."""
    words = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]+", query) if len(w) > 2]
    specific = [w for w in words if w.lower() not in _GENERIC] or words
    seen, uniq = set(), []
    for w in specific:
        if w.lower() not in seen:
            seen.add(w.lower())
            uniq.append(w)
    for size in (3, 2):
        if len(uniq) < size and size != 2:
            continue
        q = " AND ".join(f"all:{w}" for w in uniq[:size])
        if not q:
            return []
        reply = net.get(ARXIV_API + "?" + urllib.parse.urlencode({"search_query": q, "max_results": n}))
        try:
            recs = _arxiv_records(reply.body)
        except ET.ParseError:
            raise SourceError("arXiv answered with something that is not XML") from None
        if recs or len(uniq) <= 2:
            return recs
    return []


def arxiv_record(net: Net, arxiv_id: str) -> dict:
    recs = _arxiv_records(net.get(ARXIV_API + "?" + urllib.parse.urlencode({"id_list": arxiv_id})).body)
    if not recs:
        raise SourceError(f"arXiv has no paper {arxiv_id}")
    return recs[0]


def arxiv_pdf(net: Net, arxiv_id: str) -> Reply:
    return net.get(ARXIV_PDF.format(arxiv_id), max_bytes=40 * 1024 * 1024)


# ------------------------------------------------------------------ Crossref


def crossref_check(net: Net, doi: str) -> dict:
    """Confirmed title, year, journal and any retraction or correction notice. No key, no email."""
    reply = net.get(CROSSREF.format(urllib.parse.quote(doi, safe="/")))
    m = json.loads(reply.body).get("message", {})
    parts = ((m.get("issued") or {}).get("date-parts") or [[None]])[0]
    updates = [u.get("type") for u in (m.get("updated-by") or []) if u.get("type")]
    return {"title": " ".join(((m.get("title") or [""])[0]).split()), "year": parts[0] if parts else None,
            "journal": (m.get("container-title") or [None])[0], "updates": sorted(set(updates)),
            "type": m.get("type")}


# ------------------------------------------------------------------ Springer Nature open access


def springer_jats(net: Net, doi: str) -> Reply | None:
    """Open-access full text of a Springer, Nature or BMC paper, or None. Needs SPRINGER_OPENACCESS_KEY."""
    k = keys().get("SPRINGER_OPENACCESS_KEY")
    if not k or not doi.startswith(SPRINGER_PREFIXES):
        return None
    reply = net.get(SPRINGER_JATS + "?" + urllib.parse.urlencode({"q": f"doi:{doi}", "api_key": k}))
    return reply if b"<article" in reply.body else None
