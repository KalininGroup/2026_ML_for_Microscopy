"""Ground the evaluation in the literature through Valency's MCP Bond server (https://mcp.valency.io/).

    export VALENCY_TOKEN=...        # from Valency Hub > Access tokens; or one line VALENCY_TOKEN=... in .env at the
                                    # repository root (git-ignored). Never commit it.
    python scripts/valency_literature.py describe            # handshake, list_sources, and the tools' argument names
    python scripts/valency_literature.py evaluation          # papers behind each evaluation choice -> docs/literature/
    python scripts/valency_literature.py families            # literature support per molecular family -> docs/literature/

What it is for:
  evaluation  One search per evaluation question we had to answer (open-set rejection, calibration, split design,
              matching simulated to measured AFM images). The hits become the reading list and citation table for
              docs/confidence.md, so each method choice can be traced to a source instead of to memory.
  families    For each core family in the candidate library, how much literature ties it to meteorites or to
              HR-AFM imaging. This is evidence for the prior "is the unknown likely to be in our library"
              that docs/confidence.md shows the final confidence depends on. It is reported, not auto-applied.

Standard library only. Speaks MCP JSON-RPC over streamable HTTP with a bearer token, per
https://docs.valency.io/guides/api/ . Only paper identifiers, titles, years and links are written to disk,
not abstracts (Valency's terms bar storing a significant portion of content).
"""
import json, os, sys, time, urllib.request
from pathlib import Path

URL = os.environ.get("VALENCY_URL", "https://mcp.valency.io/")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "literature"

EVALUATION_QUERIES = {
    "open-set rejection": "open-set recognition: rejecting inputs whose true class is absent from the training or reference library",
    "library search with missing truth": "spectral library search false discovery rate when the true compound is not in the library",
    "calibration of confidence": "calibration of predicted probabilities reliability diagram expected calibration error",
    "selective prediction": "selective classification risk-coverage curve abstention",
    "split design and leakage": "data leakage between train and test splits scaffold or group split molecules",
    "AFM structure identification": "identifying molecular structure from high-resolution atomic force microscopy images with machine learning",
    "simulated-to-experimental gap": "probe particle model simulated AFM images compared with experiment CO tip",
    "correlated noise in image comparison": "chi-square goodness of fit with spatially correlated noise in images effective degrees of freedom",
}


def load_env(path=ROOT / ".env"):
    """Read KEY=value lines from the git-ignored .env file into the environment (existing variables win)."""
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class Bond:
    """Minimal MCP client: initialize, then tools/list and tools/call."""
    def __init__(self, url=URL, token=None):
        load_env()
        self.url, self.token, self.session, self.version, self.n = url, token or os.environ.get("VALENCY_TOKEN"), None, "2025-11-25", 0
        if not self.token:
            raise SystemExit("VALENCY_TOKEN is not set. Create a token in Valency Hub (Access tokens) and export it; see docs/literature/README.md")
        r = self._post(dict(method="initialize", params=dict(protocolVersion=self.version, capabilities={}, clientInfo=dict(name="molgenesis-eval", version="0.1"))))
        self.version = r.get("protocolVersion", self.version); self.server = r.get("serverInfo", {})
        self._post(dict(method="notifications/initialized"), notify=True)

    def _post(self, msg, notify=False):
        msg = dict(jsonrpc="2.0", **msg)
        if not notify:
            self.n += 1; msg["id"] = self.n
        h = {"Authorization": "Bearer " + self.token, "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
             "User-Agent": "molgenesis-eval/0.1"}
        if self.session: h["Mcp-Session-Id"] = self.session
        if self.n > 1 or notify: h["MCP-Protocol-Version"] = self.version
        with urllib.request.urlopen(urllib.request.Request(self.url, json.dumps(msg).encode(), h), timeout=120) as resp:
            self.session = resp.headers.get("Mcp-Session-Id") or self.session
            body, ctype = resp.read().decode("utf-8", "replace"), resp.headers.get("Content-Type", "")
        if notify or not body.strip(): return None
        if "text/event-stream" in ctype:                         # take the JSON-RPC message that answers our id
            msgs = [json.loads(l[5:].strip()) for l in body.splitlines() if l.startswith("data:") and l[5:].strip()]
            ans = [m for m in msgs if m.get("id") == msg["id"]]
            if not ans: raise RuntimeError("no answer to request %s in event stream" % msg["id"])
            data = ans[-1]
        else:
            data = json.loads(body)
        if "error" in data: raise RuntimeError("MCP error: %s" % json.dumps(data["error"])[:400])
        return data["result"]

    def tools(self):
        return {t["name"]: t for t in self._post(dict(method="tools/list", params={}))["tools"]}

    def call(self, name, **args):
        r = self._post(dict(method="tools/call", params=dict(name=name, arguments=args)))
        if r.get("isError"): raise RuntimeError("tool %s failed: %s" % (name, json.dumps(r)[:400]))
        if "structuredContent" in r: return r["structuredContent"]
        text = "\n".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")
        try: return json.loads(text)
        except ValueError: return {"text": text}


def query_arg(tool):
    """Name of the free-text argument of a search tool, read from its published schema."""
    props = tool.get("inputSchema", {}).get("properties", {}); req = tool.get("inputSchema", {}).get("required", [])
    for k in list(req) + list(props):
        if props.get(k, {}).get("type") == "string": return k
    raise RuntimeError("no string argument in schema of %s" % tool["name"])

def papers(result):
    """Pull a flat list of paper records (identifier, title, year, link only) out of whatever shape the tool returns."""
    found = []
    def walk(x):
        if isinstance(x, dict):
            if "title" in x and any(k in x for k in ("id", "paper_id", "arxiv_id", "doi", "url")):
                found.append({k: x[k] for k in ("id", "paper_id", "arxiv_id", "doi", "url", "title", "year", "published", "date", "source", "venue") if x.get(k) not in (None, "")})
            else:
                for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    walk(result); return found

def search(bond, tools, text):
    t = tools["semantic_search_papers"]
    res = bond.call("semantic_search_papers", **{query_arg(t): text})
    return papers(res), res

def table(rows, cols):
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(str(r.get(c, "")).replace("|", "/").replace("\n", " ")[:160] for c in cols) + " |" for r in rows])

def main(action):
    OUT.mkdir(parents=True, exist_ok=True)
    bond = Bond(); tools = bond.tools()
    sources = bond.call("list_sources")
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    if action == "describe":
        print("server:", {k: v for k, v in bond.server.items() if k != "icons"}, "| protocol", bond.version, "|", len(tools), "tools")
        print("list_sources:", json.dumps(sources)[:600])
        for n in ("semantic_search_papers", "search_by_abstract_batch", "count_papers", "get_keyword_trends"):
            if n in tools: print(n, "arguments:", json.dumps(tools[n].get("inputSchema", {}).get("properties", {}))[:500])
        return
    if action == "evaluation":
        out, md = {}, ["# Reading list behind the evaluation choices", "", f"Retrieved through Valency MCP Bond (`semantic_search_papers`) on {stamp}. Titles and identifiers only.",
                       "A hit is a lead to read, not a verified citation: nobody has yet checked that each paper supports the choice it is listed under.", ""]
        for topic, q in EVALUATION_QUERIES.items():
            ps, _ = search(bond, tools, q); out[topic] = dict(query=q, papers=ps)
            md += [f"## {topic}", "", f"Query: *{q}* ({len(ps)} hits)", "", table(ps[:8], ["title", "year", "doi", "id", "url"]) if ps else "No hits.", ""]
        (OUT / "evaluation_reading_list.json").write_text(json.dumps(dict(retrieved=stamp, sources=sources, topics=out), indent=1))
        (OUT / "evaluation_reading_list.md").write_text("\n".join(md), encoding="utf-8"); print("wrote", OUT / "evaluation_reading_list.md")
    if action == "families":
        if len(sys.argv) < 3: raise SystemExit("usage: valency_literature.py families ResolveFusion/catalog.json")
        cat = json.loads(Path(sys.argv[2]).read_text())
        names = {"H2Pc": "phthalocyanine", "PTCDA": "PTCDA", "hydroxy_pyrene": "hydroxypyrene", "phenanthrene_alt": "phenanthrene",
                 "bifluorenyl_model": "bifluorenyl", "fluorene_biphenyl": "fluorene"}
        skip = {"alkyl", "branched"}                               # not molecule names; a keyword count would mean nothing
        fams = sorted({g["core"] for g in cat} - skip); rows = []; seen = {}
        def count(q):                                              # papers whose abstract matches all the words, summed over years
            if q not in seen:
                r = bond.call("get_keyword_trends", query=q, granularity="year"); seen[q] = sum(p["paper_count"] for p in r.get("periods", []))
            return seen[q]
        for f in fams:
            n = names.get(f, f)
            rows.append(dict(family=f, searched_as=n, n_graphs=sum(g["core"] == f for g in cat), meteorite=count(n + " meteorite"), chondrite=count(n + " chondrite"),
                             interstellar=count(n + " interstellar"), afm=count(n + " atomic force microscopy")))
        any_met = sum((r["meteorite"] + r["chondrite"]) > 0 for r in rows)
        note = (f"{any_met} of {len(rows)} named library families have at least one abstract that also mentions meteorite or chondrite. "
                "Counts are abstracts matching all the words (`get_keyword_trends`, summed over years) in Valency's corpus; a co-mention is not a detection, "
                "and a zero is 'not found by this keyword search', not absence.")
        (OUT / "family_literature_support.json").write_text(json.dumps(dict(retrieved=stamp, note=note, rows=rows), indent=1))
        (OUT / "family_literature_support.md").write_text("# Literature support per library family\n\nRetrieved through Valency MCP Bond on " + stamp + ".\n\n" + note + "\n\n" +
            table(rows, ["family", "searched_as", "n_graphs", "meteorite", "chondrite", "interstellar", "afm"]) + "\n", encoding="utf-8")
        print(note)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "describe")
