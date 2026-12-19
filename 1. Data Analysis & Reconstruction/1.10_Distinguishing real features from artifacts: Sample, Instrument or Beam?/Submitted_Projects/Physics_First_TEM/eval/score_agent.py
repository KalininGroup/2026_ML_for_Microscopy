"""Score agent runs on dev with the official metric and compare with the rules.

    python eval/score_agent.py results/agent_traces/<run> [<run> ...]
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src"))
from score_dev import bootstrap, official  # noqa: E402
from sib.io import dev_cases  # noqa: E402

dev = {c.case: c for c in dev_cases()}
rules = pd.read_csv(ROOT / "results" / "dev_predictions_rules.csv").set_index("case")["origin"]
for run in sys.argv[1:]:
    s = pd.read_csv(Path(run) / "summary.csv").set_index("case")
    cs = [c for c in dev if c in s.index]
    t = [dev[c].label for c in cs]
    p = [s.loc[c, "label"] if isinstance(s.loc[c, "label"], str) else "" for c in cs]
    sp = [dev[c].specimen for c in cs]
    sc, ci = official(t, p, sp), bootstrap(t, p, sp)
    agree = sum(p_ == rules[c] for p_, c in zip(p, cs))
    wrong = [(c, dev[c].specimen, dev[c].label, p_, round(float(s.loc[c, 'confidence']), 2)) for c, p_ in zip(cs, p) if p_ != dev[c].label]
    print(f"{Path(run).name}: n={len(cs)} " + "  ".join(f"{k} {sc[k]:.1f} [{ci[k][0]:.1f},{ci[k][1]:.1f}]" for k in sc)
          + f"  cost ${s.cost_usd.sum():.2f}  tools/case {s.n_tool_calls.mean():.1f}  agree-with-rules {agree}/{len(cs)}")
    for w in wrong:
        print("   wrong:", w, "rules:", rules[w[0]])
