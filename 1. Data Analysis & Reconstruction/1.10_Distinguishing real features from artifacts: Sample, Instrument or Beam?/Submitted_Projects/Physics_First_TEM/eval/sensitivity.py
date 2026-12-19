"""Robustness of the submitted rules to the declared physics constants (judge question: is 89.0 a knife edge?).

    python eval/sensitivity.py   (-> results/sensitivity.csv)

Thresholds stay calibrated on v1+v2 synthetic (as submitted). On dev we recompute the two prior features under
scaled constants: critical dose Dc x f (f = 0.5 ... 2; literature range for cold proteins 15-20 e/A^2 is f = 0.75-1)
and the graphene knock-on threshold (78-94 kV; Meyer 2012 reports ~80-86 kV).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from evaluate import load_sim  # noqa: E402
from score_dev import official  # noqa: E402
from sib import physics_priors as PP  # noqa: E402
from sib import rules  # noqa: E402
from sib.io import dev_cases  # noqa: E402

RAW = ROOT / "results" / "raw"
ch = pd.read_csv(RAW / "feat_challenge.csv")
dev = ch[ch.split == "dev"].reset_index(drop=True)
meta = {c.case: c.meta for c in dev_cases()}
thr = rules.calibrate(load_sim([RAW / "feat_v1.csv", RAW / "feat_v2.csv"]), 0.99)
t, sp = list(dev.label), list(dev.specimen)
dc0, ko0 = dict(PP.DC300), dict(PP.KNOCKON_KV)
rows = []
for f in (0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0):
    for ko in (78, 82, 86, 90, 94):
        PP.DC300.update({k: v * f for k, v in dc0.items()})
        PP.KNOCKON_KV.update({"gr": float(ko)})
        d = dev.copy()
        for i, r in d.iterrows():
            p = PP.prior_features(meta[r.case])
            d.loc[i, "pri_radiolysis_q"], d.loc[i, "pri_knockon_p"] = p["radiolysis_q"], p["knockon_p"]
        s = official(t, list(rules.predict(d, thr, True)[0]), sp)
        rows.append(dict(dc_factor=f, knockon_kV=ko, final=round(s["final"], 1)))
PP.DC300.update(dc0); PP.KNOCKON_KV.update(ko0)
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "sensitivity.csv", index=False)
print(out.pivot(index="dc_factor", columns="knockon_kV", values="final").to_string())
