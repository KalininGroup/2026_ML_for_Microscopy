"""Side-group Valency pass (FINAL PUSH 2). Reuses the team's Valency MCP client; the token is read from the
git-ignored team .env by the client's own loader and is never printed. Writes only titles, ids, years, links and
hit counts (Valency terms: no stored abstracts). Output under C:\\Temp, never D:.

    python -B side_group_pass.py
"""
import json, sys, time
from pathlib import Path

CLIENT = Path("C:/Temp/mic-hackathon-3/swarm/preprints/client")
TEAM_ENV = Path("C:/Temp/mic-hackathon-3/team/repo/.env")
OUT = Path("C:/Temp/mic-hackathon-3/valency-causal")
sys.path.insert(0, str(CLIENT))
import valency_literature as vl  # noqa: E402  (module-level code only defines things)

# The topics the status document says our 39 calls missed, plus the abstention and conformer questions.
QUERIES = {
    "Sader-Jarvis force from frequency shift": "Sader Jarvis conversion of frequency shift to tip-sample force in frequency modulation atomic force microscopy",
    "oscillation amplitude averaging": "effect of oscillation amplitude on frequency shift contrast in non-contact AFM of molecules",
    "CO tip lateral stiffness and tilt": "CO-functionalised tip lateral stiffness and tilt effect on molecular contrast in AFM",
    "tip height offset and contrast": "tip height dependence of frequency shift contrast over organic molecules on metal surfaces",
    "Pauli repulsion versus electrostatics in AFM": "Pauli repulsion and electrostatic forces contributing to non-contact AFM contrast of molecules",
    "tautomer and charge state in AFM": "tautomer identification with scanning probe microscopy of phthalocyanine on surfaces",
    "out-of-plane hydrogen in AFM": "out-of-plane hydrogen atoms in high-resolution AFM images of adsorbed molecules",
    "drift and scan artefacts in AFM": "scan line artefacts thermal drift and piezo creep in atomic force microscopy images",
    "nuisance parameters in AFM model fitting": "fitting probe particle model parameters to measured atomic force microscopy images",
    "ML on residuals of physical models": "hybrid physics and machine learning residual model for image simulation",
}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vl.load_env(TEAM_ENV)                                   # sets VALENCY_TOKEN from the team .env; value not printed
    bond = vl.Bond(); tools = bond.tools()
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    log, rows = [], {}
    for topic, q in QUERIES.items():
        ps, _ = vl.search(bond, tools, q)
        keep = [{k: p.get(k) for k in ("title", "year", "doi", "id", "url") if p.get(k) not in (None, "")} for p in ps[:10]]
        rows[topic] = dict(query=q, hits=len(ps), papers=keep)
        log.append(dict(time=stamp, topic=topic, query=q, hits=len(ps)))
        print(f"{len(ps):3d} hits  {topic}")
    (OUT / "causal_calls.json").write_text(json.dumps(dict(retrieved=stamp, calls=log), indent=1), encoding="utf-8")
    (OUT / "causal_results.json").write_text(json.dumps(dict(retrieved=stamp, topics=rows), indent=1), encoding="utf-8")
    md = ["# Side-group Valency pass", "", f"Retrieved through Valency MCP Bond (`semantic_search_papers`) on {stamp}. "
          "Titles and identifiers only. A hit is a lead to read, not a verified citation.", ""]
    for topic, r in rows.items():
        md += [f"## {topic}", "", f"Query: *{r['query']}* ({r['hits']} hits)", ""]
        md += [f"- {p.get('title','(no title)')} ({p.get('year','?')}) {p.get('doi') or p.get('url') or p.get('id','')}" for p in r["papers"]] or ["No hits."]
        md += [""]
    (OUT / "CAUSAL-PASS.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", OUT / "CAUSAL-PASS.md", "| calls:", len(log))


if __name__ == "__main__":
    main()
