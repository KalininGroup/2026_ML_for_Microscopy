"""Example decision traces, chosen by a fixed rule (not the prettiest ones):
the FIRST episode of rep0, the first wrong stop of rep0 and the first abstention of rep0.
Usage: python eval/agent_traces.py --config subset_v1 --run claude-opus-5-5__lam0.1__full
Output: results/agent/<cfg>/test/<run>/example_traces.md
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--config", default="subset_v1"); ap.add_argument("--run", default="claude-opus-5-5__lam0.1__full")
a = ap.parse_args()
d = ROOT / f"results/agent/{a.config}/test/{a.run}"
recs = [json.loads(l) for l in (d / "rep0.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
picks = [("first episode", recs[0]),
         ("first wrong stop", next((r for r in recs if r["error_pp"] is not None and r["error_pp"] > 5), None)),
         ("first abstention", next((r for r in recs if r["decision"]["action"] == "abstain"), None))]
out = [f"# Example traces · {a.config} · {a.run}", "", "Chosen by fixed rule (see docstring).", ""]
for lab, r in picks:
    if r is None:
        out += [f"## {lab}: none", ""]; continue
    out += [f"## {lab}: `{r['roi']}`", f"- reference {r['reference_fraction']:.3f} · decision **{r['decision']['action']}**"
            + (f" {r['decision']['fraction']:.3f} (error {r['error_pp']:.1f} pp)" if r["error_pp"] is not None else "")
            + f" · U@0.1 {r['utility@0.1']:+.2f} · views {', '.join(r['decision']['views'])}", ""]
    for m in r["messages"][1:]:
        for b in (m["content"] if isinstance(m["content"], list) else []):
            if b.get("type") == "text" and b["text"].strip():
                out.append(f"> {b['text'].strip()}")
            elif b.get("type") == "tool_use":
                out.append(f"- **{b['name']}** `{json.dumps(b['input'], ensure_ascii=False)}`")
            elif b.get("type") == "tool_result":
                c = b["content"]
                c = "[image]" if isinstance(c, list) else str(c)[:300]
                out.append(f"  - → `{c}`")
    out.append("")
(d / "example_traces.md").write_text("\n".join(out), encoding="utf-8")
print(d / "example_traces.md")
