import pickle, sys, collections
import numpy as np
from cascade_hunters.baseline import Baseline
items = pickle.load(open(sys.argv[1], "rb"))
B = Baseline()
res = collections.defaultdict(lambda: [0, 0, 0])
for it in items:
    p = B.predict(it["didv"], it["gate"])
    exact = p["theta"] == it["theta"] and p["eps"] == it["eps"] and p["w0w1"] == it["w0w1"]
    near = abs(p["theta"] - it["theta"]) <= 0.021 and abs(p["eps"] - it["eps"]) <= 1.0001 and abs(p["w0w1"] - it["w0w1"]) < 1e-6
    for key in [(it["level"], it["profile"]), (it["level"], "ALL")]:
        r = res[key]; r[0] += 1; r[1] += exact; r[2] += near
for k in sorted(res):
    n, e, nr = res[k]; print(f"{k[0]:7s} {k[1]:14s} n={n:3d} exact={e/n:.2f} near={nr/n:.2f}")
lv = {l: res[(l, "ALL")][2] / res[(l, "ALL")][0] for l in ("easy", "medium", "hard")}
print("overall", (lv["easy"] + 2 * lv["medium"] + 3 * lv["hard"]) / 6)
