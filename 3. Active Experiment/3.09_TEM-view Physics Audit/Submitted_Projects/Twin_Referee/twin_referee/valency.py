"""The referee's own calls to Valency MCP Bond: every law's sources are re-checked live, and each call is sealed in the log.

    export VALENCY_TOKEN=...                       # a Valency Hub access token: hub.valency.io/settings/access-tokens
    python -m twin_referee literature              # about 46 calls; writes evidence/valency/bond_ledger.jsonl and bond_check.json

The code, not the agent, makes these calls. For each source behind a law it asks Valency MCP Bond three things:
  1. get_paper_by_id: does the cited paper resolve, and to what title, DOI and date?
  2. semantic_search_papers: does the search stored beside the law (in laws.py) still find it in the top five?
  3. find_similar_papers: which other papers treat the same physics? These are listed beside the law as further reading.
Every call goes into a hash-chained log with Valency's request id, the same kind of log as the experiments, so the literature check
can be audited like the measurements. No abstracts are stored. The agent's why() tool uses the same client when VALENCY_TOKEN is set.
"""
import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

URL = os.environ.get("VALENCY_URL", "https://mcp.valency.io/")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "evidence" / "valency"
LEAN = dict(include_abstract=False, enrich_citations=False, max_authors=3)


def available():
    return bool(os.environ.get("VALENCY_TOKEN"))


@asynccontextmanager
async def bond():
    """An MCP session with Valency MCP Bond over streamable HTTP, authenticated with VALENCY_TOKEN. Works with mcp 1.x and 2.x."""
    token = os.environ.get("VALENCY_TOKEN")
    if not token:
        raise RuntimeError("Set VALENCY_TOKEN to a Valency Hub access token (hub.valency.io/settings/access-tokens).")
    from mcp import ClientSession
    import mcp.client.streamable_http as sh
    headers = {"Authorization": f"Bearer {token}"}
    if hasattr(sh, "streamablehttp_client"):                                   # mcp 1.x
        async with sh.streamablehttp_client(URL, headers=headers) as streams:
            async with ClientSession(streams[0], streams[1]) as s:
                await s.initialize()
                yield s
    else:                                                                       # mcp 2.x
        async with sh.create_mcp_http_client(headers=headers) as http:
            async with sh.streamable_http_client(URL, http_client=http) as streams:
                async with ClientSession(streams[0], streams[1]) as s:
                    await s.initialize()
                    yield s


async def call(s, tool, **args):
    """Call one Valency tool. Returns its JSON answer and Valency's request id."""
    r = await s.call_tool(tool, args)
    text = "".join(getattr(c, "text", "") for c in r.content)
    if getattr(r, "isError", False) or getattr(r, "is_error", False):
        raise RuntimeError(f"Valency {tool} failed: {text[:300]}")
    try:
        data = json.loads(text)                     # Valency answers with a JSON document as text
    except ValueError:
        sc = getattr(r, "structuredContent", None) or getattr(r, "structured_content", None) or {}
        data = json.loads(sc["result"]) if isinstance(sc.get("result"), str) else sc
    return data, (data.get("_meta") or {}).get("request_id")


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def cited_id(url):
    return url.rstrip("/").split("/")[-1]


def brief(p):
    return dict(id=p.get("base_id") or p.get("id"), title=p.get("title"), doi=p.get("doi") or None,
                date=((p.get("dates") or {}).get("first_available") or {}).get("value"), source=p.get("source"))


async def check_sources(ledger, laws, top=5, related=3, log=print):
    """The live literature check. Writes one hash-chained row per call into ledger and returns a summary per source."""
    refs = {}
    for k, x in laws.items():
        for c in x.cites:
            refs.setdefault(c["text"], dict(c, laws=[]))["laws"].append(k)
    searches, out = {}, []
    async with bond() as s:
        for ref in refs.values():
            pid = cited_id(ref["url"])
            row = dict(laws=ref["laws"], reference=ref["text"], cited_id=pid, query=ref["valency_query"], request_ids={})
            data, rid = await call(s, "get_paper_by_id", paper_id=pid, **LEAN)
            paper = brief(data.get("paper") or {}) if data.get("found", True) and data.get("paper") else None
            row.update(found=paper is not None, paper=paper)
            row["request_ids"]["get_paper_by_id"] = rid
            ledger.add("literature", tool="get_paper_by_id", laws=ref["laws"], reference=ref["text"], paper_id=pid, request_id=rid,
                       found=row["found"], title=paper and paper["title"], doi=paper and paper["doi"])
            q = ref["valency_query"]
            if q not in searches:
                data, rid = await call(s, "semantic_search_papers", query=q, limit=top, **LEAN)
                searches[q] = ([brief(p) for p in data.get("papers", [])], rid)
                ledger.add("literature", tool="semantic_search_papers", query=q, request_id=rid, top=[p["id"] for p in searches[q][0]])
            hits, rid = searches[q]
            doi = paper and paper["doi"]
            rank = next((i + 1 for i, p in enumerate(hits) if p["id"] == pid or (doi and p["doi"] == doi)), None)
            row.update(rank_in_search=rank)
            row["request_ids"]["semantic_search_papers"] = rid
            try:
                data, rid = await call(s, "find_similar_papers", paper_id=pid, limit=related, **LEAN)
                row["related"] = [brief(p) for p in data.get("papers", [])]
            except RuntimeError as e:                                           # some papers have no embedding yet
                rid, row["related"] = None, []
                row["related_error"] = str(e)[:200]
            row["request_ids"]["find_similar_papers"] = rid
            ledger.add("literature", tool="find_similar_papers", reference=ref["text"], paper_id=pid, request_id=rid,
                       related=[p["id"] for p in row["related"]])
            log(f"{ref['text'][:60]:60}  resolves: {row['found']!s:5}  rank in its search: {rank}  related: {len(row['related'])}")
            out.append(row)
    return out


def literature(ledger_path=OUT / "bond_ledger.jsonl", summary_path=OUT / "bond_check.json"):
    from .laws import LAWS
    from .referee import Ledger
    ledger = Ledger(ledger_path)
    start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rows = asyncio.run(check_sources(ledger, LAWS))
    n = len(rows)
    found = sum(r["found"] for r in rows)
    ranked = sum(r["rank_in_search"] is not None for r in rows)
    calls = sum(1 for x in ledger.rows if x["kind"] == "literature" and x["time"] >= start)
    summary = dict(checked=start, endpoint=URL, tool="Valency MCP Bond", calls=calls, sources=n, resolve=found, found_again_by_stored_search=ranked,
                   log=rel(ledger_path), log_intact=ledger.intact(), rows=rows)
    Path(summary_path).write_text(json.dumps(summary, indent=1) + "\n")
    print(f"\n{found} of {n} sources resolve; {ranked} of {n} are found again by the search stored beside their law; {calls} calls, "
          f"log intact: {ledger.intact()}\nwrote {rel(summary_path)} and {rel(ledger_path)}")
    return summary


async def why_live(law, ledger, top=3):
    """For the agent's why() tool: re-run each source's stored search through Valency MCP Bond and log it."""
    out = []
    async with bond() as s:
        for c in law.cites:
            data, rid = await call(s, "semantic_search_papers", query=c["valency_query"], limit=top, **LEAN)
            hits = [brief(p) for p in data.get("papers", [])]
            ledger.add("literature", tool="semantic_search_papers", law=law.id, query=c["valency_query"], request_id=rid, top=[p["id"] for p in hits])
            out.append(dict(source=c["text"], url=c["url"], valency_request_id=rid,
                            found_now=[dict(title=p["title"], id=p["id"], date=p["date"]) for p in hits]))
    return out
