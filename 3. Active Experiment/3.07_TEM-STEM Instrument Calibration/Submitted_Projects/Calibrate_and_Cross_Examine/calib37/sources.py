"""The literature behind the report, checked live through Valency MCP Bond by this code.

    export VALENCY_TOKEN=...            # a Valency Hub access token: hub.valency.io/settings/access-tokens
    python -m calib37.sources           # about 12 calls; writes results/sources_check.json and results/sources_ledger.jsonl

For every source the report leans on, the code asks Valency MCP Bond three things:
  1. get_paper_by_id: does the cited paper resolve, and to which title, authors and DOI?
  2. semantic_search_papers: does the search stored beside the source still find it in the top five?
  3. attribution: are the authors we name, and any other attribution of the same paper we rely on, on the paper's record?
The third one found a mistake before we submitted: the challenge 2.2 README credits the graphene video's paper to Valleti,
Ziatdinov and Kalinin, but its arXiv and PubMed records list Kalinin, Dyck, Jesse and Ziatdinov. Every call goes into a
hash-chained log with Valency's request id. No abstracts are stored.
"""
import asyncio
import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

URL = os.environ.get("VALENCY_URL", "https://mcp.valency.io/")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
LEAN = dict(include_abstract=False, enrich_citations=False, max_authors=20)

# what the report uses each source for, the authors it names, and a search that should find it again
SOURCES = [
    dict(id="2006.10267", cited_as="Kalinin, Dyck, Jesse and Ziatdinov, Science Advances 7, eabd5084 (2021)",
         authors=["Kalinin", "Dyck", "Jesse", "Ziatdinov"], doi="10.1126/sciadv.abd5084",
         other_attributions={"challenge 2.2 README": ["Valleti", "Ziatdinov", "Kalinin"]},
         used_for="the real graphene video of track B: Nion UltraSTEM 200, 100 kV, 30 mrad, HAADF from 80 mrad, 20 pA, 33.5 s per frame; "
                  "figure captions give an image size of 16 nm",
         query="variational autoencoder order parameters electron beam induced dynamics silicon-doped graphene STEM movie"),
    dict(id="0709.1163", cited_as="Castro Neto, Guinea, Peres, Novoselov and Geim, Rev. Mod. Phys. 81, 109 (2009)",
         authors=["Castro Neto", "Guinea", "Peres", "Novoselov", "Geim"], doi="10.1103/RevModPhys.81.109",
         used_for="graphene's carbon-carbon distance, about 1.42 Å: the ruler of track B",
         query="review of the electronic properties of graphene, Dirac electrons, honeycomb lattice carbon-carbon distance"),
    dict(id="22051035", cited_as="Treacy, Microscopy and Microanalysis (2011)", authors=["Treacy"],
         doi="10.1017/S1431927611012074",
         used_for="measured ADF exponents of light atoms fall below the elastic-scattering prediction; inelastic scattering into the "
                  "detector proposed as the cause (our real Si/C exponent, 1.38, sits below TEM-view's 1.71 to 1.74)",
         query="Z dependence of elastic electron scattering by single atoms into annular dark-field detectors, exponent lower than "
               "predicted, inelastic contribution"),
    dict(id="20336141", cited_as="Krivanek et al., Nature 464, 571 (2010)", authors=["Krivanek", "Pennycook"], doi="10.1038/nature08879",
         used_for="atom-by-atom ADF identification of light atoms, the measurements Treacy compares with",
         query="atom-by-atom chemical identification by annular dark-field imaging of monolayer boron nitride in aberration-corrected STEM"),
]


class Ledger:
    """Append-only JSON lines, each row carrying the hash of the one before, so a changed or missing row shows."""

    def __init__(self, path):
        self.path = Path(path)
        self.rows = [json.loads(x) for x in self.path.read_text().splitlines()] if self.path.exists() else []

    def add(self, kind, **kw):
        row = dict(kind=kind, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), prev=self.rows[-1]["hash"] if self.rows else None, **kw)
        row["hash"] = hashlib.sha256(json.dumps({k: v for k, v in row.items() if k != "hash"}, sort_keys=True).encode()).hexdigest()
        self.rows.append(row)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def intact(self):
        prev = None
        for r in self.rows:
            h = hashlib.sha256(json.dumps({k: v for k, v in r.items() if k != "hash"}, sort_keys=True).encode()).hexdigest()
            if r["hash"] != h or r["prev"] != prev:
                return False
            prev = r["hash"]
        return True


@asynccontextmanager
async def bond():
    """An MCP session with Valency MCP Bond over streamable HTTP, authenticated with VALENCY_TOKEN (mcp 1.x and 2.x)."""
    token = os.environ.get("VALENCY_TOKEN")
    if not token:
        raise SystemExit("Set VALENCY_TOKEN to a Valency Hub access token (hub.valency.io/settings/access-tokens).")
    from mcp import ClientSession
    import mcp.client.streamable_http as sh
    headers = {"Authorization": f"Bearer {token}"}
    if hasattr(sh, "streamablehttp_client"):
        async with sh.streamablehttp_client(URL, headers=headers) as streams:
            async with ClientSession(streams[0], streams[1]) as s:
                await s.initialize()
                yield s
    else:
        async with sh.create_mcp_http_client(headers=headers) as http:
            async with sh.streamable_http_client(URL, http_client=http) as streams:
                async with ClientSession(streams[0], streams[1]) as s:
                    await s.initialize()
                    yield s


async def call(s, tool, **args):
    r = await s.call_tool(tool, args)
    text = "".join(getattr(c, "text", "") for c in r.content)
    if getattr(r, "isError", False) or getattr(r, "is_error", False):
        raise RuntimeError(f"Valency {tool} failed: {text[:300]}")
    try:
        data = json.loads(text)
    except ValueError:
        sc = getattr(r, "structuredContent", None) or getattr(r, "structured_content", None) or {}
        data = json.loads(sc["result"]) if isinstance(sc.get("result"), str) else sc
    return data, (data.get("_meta") or {}).get("request_id")


def surname_on(name, authors):
    return any(name.lower() in a.lower() for a in authors)


async def check(ledger, log=print):
    out = []
    async with bond() as s:
        for src in SOURCES:
            data, rid = await call(s, "get_paper_by_id", paper_id=src["id"], **LEAN)
            p = data.get("paper") if data.get("found", True) else None
            authors = (p or {}).get("authors") or []
            row = dict(id=src["id"], cited_as=src["cited_as"], used_for=src["used_for"], found=p is not None,
                       title=(p or {}).get("title"), doi=(p or {}).get("doi") or None, record_authors=authors,
                       doi_matches=bool(p) and ((p.get("doi") or "").lower() == src["doi"].lower()),
                       our_authors_on_record={a: surname_on(a, authors) for a in src["authors"]}, request_ids=dict(get_paper_by_id=rid))
            row["other_attributions"] = {who: {a: surname_on(a, authors) for a in names} for who, names in src.get("other_attributions", {}).items()}
            ledger.add("source", tool="get_paper_by_id", paper_id=src["id"], request_id=rid, found=row["found"], title=row["title"],
                       doi=row["doi"], authors=authors)
            data, rid = await call(s, "semantic_search_papers", query=src["query"], limit=5, **LEAN)
            hits = data.get("papers", [])
            rank = next((i + 1 for i, h in enumerate(hits) if (h.get("base_id") or h.get("id")) == src["id"]
                         or (h.get("doi") or "").lower() == src["doi"].lower()), None)
            row.update(query=src["query"], rank_in_search=rank)
            row["request_ids"]["semantic_search_papers"] = rid
            ledger.add("source", tool="semantic_search_papers", query=src["query"], request_id=rid,
                       top=[h.get("base_id") or h.get("id") for h in hits])
            wrong = {who: [a for a, ok in v.items() if not ok] for who, v in row["other_attributions"].items()}
            row["attribution_problems"] = {who: names for who, names in wrong.items() if names}
            log(f"{src['cited_as'][:58]:58} resolves {row['found']!s:5} DOI {row['doi_matches']!s:5} our authors "
                f"{all(row['our_authors_on_record'].values())!s:5} search rank {rank}  {row['attribution_problems'] or ''}")
            out.append(row)
    return out


def main():
    RES.mkdir(exist_ok=True)
    ledger = Ledger(RES / "sources_ledger.jsonl")
    start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rows = asyncio.run(check(ledger))
    summary = dict(checked=start, endpoint=URL, tool="Valency MCP Bond", sources=len(rows), resolve=sum(r["found"] for r in rows),
                   doi_matches=sum(r["doi_matches"] for r in rows), our_authors_all_on_record=sum(all(r["our_authors_on_record"].values()) for r in rows),
                   found_again_by_stored_search=sum(r["rank_in_search"] is not None for r in rows),
                   attribution_problems={r["id"]: r["attribution_problems"] for r in rows if r["attribution_problems"]},
                   log="results/sources_ledger.jsonl", log_intact=ledger.intact(), rows=rows)
    (RES / "sources_check.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"\n{summary['resolve']} of {len(rows)} resolve, {summary['doi_matches']} DOIs match, our authors are on the record for "
          f"{summary['our_authors_all_on_record']}, {summary['found_again_by_stored_search']} found again by their stored search; "
          f"attribution problems: {summary['attribution_problems'] or 'none'}; log intact {summary['log_intact']}")


if __name__ == "__main__":
    main()
