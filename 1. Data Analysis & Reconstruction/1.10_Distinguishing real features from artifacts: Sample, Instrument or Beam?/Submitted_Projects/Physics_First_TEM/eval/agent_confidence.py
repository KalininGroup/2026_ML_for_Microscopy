"""Is the agent's stated confidence an honest "not sure"? AUROC of confidence for correctness and selective
accuracy on dev, per run.

    python eval/agent_confidence.py   (-> results/agent_confidence.csv)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sib.io import dev_cases  # noqa: E402

T = {c.case: c.label for c in dev_cases()}
rows = []
for run in sorted((ROOT / "results" / "agent_traces").iterdir()):
    if not run.is_dir() or "test" in run.name or "smoke" in run.name:
        continue
    c, ok = [], []
    for f in run.glob("case-*.json"):
        r = json.loads(f.read_text(encoding="utf8"))
        v = r.get("verdict") or {}
        if r["case"] in T:
            c.append(float(v.get("confidence", 0)))
            ok.append(v.get("label") == T[r["case"]])
    if len(c) < 30:
        continue
    c, ok = np.array(c), np.array(ok)
    hi = c >= 0.8
    rows.append(dict(run=run.name, accuracy=ok.mean(), mean_confidence=c.mean(),
                     auroc=roc_auc_score(ok, c) if 0 < ok.mean() < 1 else np.nan,
                     n_conf_ge_0p8=int(hi.sum()), acc_conf_ge_0p8=ok[hi].mean() if hi.any() else np.nan,
                     acc_conf_lt_0p8=ok[~hi].mean() if (~hi).any() else np.nan))
d = pd.DataFrame(rows).round(3)
d.to_csv(ROOT / "results" / "agent_confidence.csv", index=False)
print(d.to_string(index=False))
