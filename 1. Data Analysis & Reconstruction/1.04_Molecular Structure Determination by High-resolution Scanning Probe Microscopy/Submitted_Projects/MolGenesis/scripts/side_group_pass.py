"""Side-group Valency pass (FINAL PUSH 2). Reuses the team's Valency MCP client; the token is read from the
git-ignored team .env by the client's own loader and is never printed. Writes only titles, ids, years, links and
hit counts (Valency terms: no stored abstracts). Output under C:\\Temp, never D:.

    python -B side_group_pass.py
"""
import json, sys, time
from pathlib import Path

CLIENT = Path("C:/Temp/mic-hackathon-3/swarm/preprints/client")
TEAM_ENV = Path("C:/Temp/mic-hackathon-3/team/repo/.env")
OUT = Path("C:/Temp/mic-hackathon-3/valency-sidegroup")
sys.path.insert(0, str(CLIENT))
import valency_literature as vl  # noqa: E402  (module-level code only defines things)

# The topics the status document says our 39 calls missed, plus the abstention and conformer questions.
QUERIES = {
    "OH vs NH2 vs ethyl vs COOH contrast in CO-tip AFM": "CO-tip atomic force microscopy distinguishing hydroxyl, amine, ethyl and carboxylic acid groups on a molecule",
    "carbonyl versus ether contrast": "non-contact AFM with CO-functionalised tip imaging carbonyl and ether oxygen in organic molecules",
    "conformers and torsions on a surface": "adsorbed molecule conformation torsion angle determined from high-resolution AFM or STM images on a metal surface",
    "methyl and side-group identification": "identifying methyl and substituent groups of adsorbed polycyclic aromatic molecules from atomic force microscopy",
    "tip-molecule forces and blur": "tip functionalisation and tip-sample forces that limit resolution of functional groups in CO tip AFM",
    "probe particle simulation of AFM images": "probe particle model simulation of AFM frequency shift images of molecules with tip relaxation",
    "abstention when evidence is insufficient": "selective prediction abstain when evidence is insufficient structure assignment uncertain",
    "molecular identification from AFM with machine learning": "machine learning identification of molecular structure from atomic force microscopy images including side groups",
    "surface relaxation of molecules in AFM": "relaxation of molecular geometry on a surface compared with gas phase in scanning probe simulation",
    "edge cases in AFM molecule recognition": "failure cases and misidentification in atomic force microscopy molecule recognition",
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
    (OUT / "side_group_calls.json").write_text(json.dumps(dict(retrieved=stamp, calls=log), indent=1), encoding="utf-8")
    (OUT / "side_group_results.json").write_text(json.dumps(dict(retrieved=stamp, topics=rows), indent=1), encoding="utf-8")
    md = ["# Side-group Valency pass", "", f"Retrieved through Valency MCP Bond (`semantic_search_papers`) on {stamp}. "
          "Titles and identifiers only. A hit is a lead to read, not a verified citation.", ""]
    for topic, r in rows.items():
        md += [f"## {topic}", "", f"Query: *{r['query']}* ({r['hits']} hits)", ""]
        md += [f"- {p.get('title','(no title)')} ({p.get('year','?')}) {p.get('doi') or p.get('url') or p.get('id','')}" for p in r["papers"]] or ["No hits."]
        md += [""]
    (OUT / "SIDE-GROUP-PASS.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", OUT / "SIDE-GROUP-PASS.md", "| calls:", len(log))


if __name__ == "__main__":
    main()
