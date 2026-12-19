"""2.3 feasibility (scout S5): baseline correlation matcher, profiled over the gate-calibration nuisance.

For every candidate cascade, take the max Pearson correlation over a grid of (V_cnp, lever-arm error, gate
non-linearity c_nl) instead of assuming the nominal nu = V_g / 9.5 V. Grid ranges come from the public generator
(_pseudo_set.FAMILIES at level hard x2, jitter 1.3), not from dev answers.
Needs: cascade-hunters on PYTHONPATH and CASCADE_HUNTERS_DATA pointing at the CURRENT HF dataset (15 Dec 2026 set).
    python t23_s5_gatefit.py dev out.csv   ->   python -m cascade_hunters.score out.csv
"""
import sys, csv, itertools
import numpy as np
import cascade_hunters as ch
from cascade_hunters.baseline import Baseline, prep, DV, STEP
from cascade_hunters._pseudoexp import gate_to_nu

split, out = sys.argv[1], sys.argv[2]
b = Baseline(); names = list(b.cand); C = np.stack([b.cand[n] for n in names]); row = {r["name"]: r for r in b.index}
combos = list(itertools.product(np.arange(-1.6, 1.61, 0.2), np.arange(-0.09, 0.091, 0.015), np.arange(-0.14, 0.141, 0.035)))
rows = []
for pid in ch.pseudo_ids(split):
    pe = ch.load_pseudo(pid, split)
    X = prep(pe["didv"], b.bias); x = (X - X.mean()).ravel(); x /= np.linalg.norm(x)
    best = np.full(len(names), -1.0)
    for v, r, c in combos:
        nu = gate_to_nu(pe["gate"], v, DV * (1 + r), c)
        if not np.all(np.isfinite(nu)): continue
        idx = np.clip(np.round((nu + 4) / STEP).astype(int), 0, C.shape[2] - 1)
        Y = C[:, :, idx].reshape(len(names), -1); Y = Y - Y.mean(1, keepdims=True)
        best = np.maximum(best, (Y @ x) / np.linalg.norm(Y, axis=1))
    p = row[names[int(np.argmax(best))]]
    rows.append(dict(id=pid, theta=p["theta"], eps=p["eps"], w0w1=p["w0w1"]))
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "theta", "eps", "w0w1"]); w.writeheader(); w.writerows(rows)
print("wrote", len(rows), "rows to", out)
