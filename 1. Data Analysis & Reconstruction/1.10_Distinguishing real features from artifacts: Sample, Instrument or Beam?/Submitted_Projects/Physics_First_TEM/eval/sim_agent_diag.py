"""Did the digital-twin experiments discriminate? For every case where the agent simulated hypotheses of at least
two different classes, take the class whose simulations had the lowest mean mismatch and compare with the truth.

    python eval/sim_agent_diag.py results/agent_traces/<run> [...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sib.io import dev_cases  # noqa: E402

CLS = {"sample": "sample", "focus_step": "instrument", "astig_step": "instrument", "unlogged_drift": "instrument",
       "beam_damage": "beam"}
truth = {c.case: c.label for c in dev_cases()}
rows = []
for run in sys.argv[1:]:
    for f in sorted(Path(run).glob("case-*.json")):
        r = json.loads(f.read_text(encoding="utf8"))
        best = {}
        for t in r["trace"]:
            if t.get("tool") != "simulate_hypothesis" or "hypothesis" not in t.get("output", {}):
                continue
            o = t["output"]
            mm = [v for k, v in o.items() if k.startswith("mismatch")][0]
            c = CLS[o["hypothesis"]]
            best[c] = min(best.get(c, np.inf), float(np.mean(mm)))
        v = r.get("verdict") or {}
        rows.append(dict(run=Path(run).name, case=r["case"], truth=truth.get(r["case"]), agent=v.get("label"),
                         n_classes_simulated=len(best), sim_choice=min(best, key=best.get) if best else None))
d = pd.DataFrame(rows)
m = d[d.n_classes_simulated >= 2]
print(f"cases with >= 2 classes simulated: {len(m)}/{len(d)}")
print(f"simulation-only choice correct: {(m.sim_choice == m.truth).mean():.2f}; agent verdict correct on the same cases: {(m.agent == m.truth).mean():.2f}")
print(f"agent followed the simulation: {(m.agent == m.sim_choice).mean():.2f}")
print(pd.crosstab(m.truth, m.sim_choice))
