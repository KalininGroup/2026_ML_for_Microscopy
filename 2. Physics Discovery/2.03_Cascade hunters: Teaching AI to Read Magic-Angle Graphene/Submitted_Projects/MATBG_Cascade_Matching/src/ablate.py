"""python ablate.py gpu config n : planted items after index 0, same items for every config. Ranges of switched-off parameters are set to zero width."""
import sys, pickle, numpy as np, torch
from matcher import Matcher
from evaluate import decide
from cascade_hunters.score import score
CFG = {"full": [], "no_gate": [0, 1, 2], "no_bias_axis": [3, 4], "no_axis": [0, 1, 2, 3, 4], "no_nonlinear": [2, 4]}
g, names, n = int(sys.argv[1]), sys.argv[2].split(","), int(sys.argv[3]); M = Matcher(f"cuda:{g}"); lo, hi = M.lo.clone(), M.hi.clone()
S = [s for s in pickle.load(open("results/synth_val.pkl", "rb"))[1800:] if s["level"] != "easy"][:n]; out = {}
for c in names:
    M.lo, M.hi = lo.clone(), hi.clone()
    for k in CFG[c]: M.lo[k] = M.hi[k] = 0.
    R = {s["id"]: decide(M.fit(s["didv"].astype(float), s["gate"].astype(float), s["bias"].astype(float))[0], .01, "near")[0] for s in S}
    A = {s["id"]: s for s in S}; r = score(R, A); ax = [s["id"] for s in S if s["profile"] in ("miscalibrated", "mixed") and s["level"] == "hard"]
    h = score({i: R[i] for i in ax}, {i: A[i] for i in ax})["hard"]
    out[c] = dict(medium_near=r["medium"]["near"], hard_near=r["hard"]["near"], hard_exact=r["hard"]["exact"], hard_axis_near=h["near"], hard_axis_n=h["n"], n=len(S)); print(c, out[c], flush=True)
pickle.dump(out, open(f"results/ablate_{g}.pkl", "wb"))
