import sys, math
import numpy as np
import h, t2

seed = 28
f, keep, ps, used = h.evaluate(seed, t2.make_edge(T=6.0, se_frac=0.12))
R, imgs, px = h.load(seed)
x0, y0 = R["centre"]
lo, hi = R["params"]["size_nm"]
allp = [p for p in R["parts"] if abs(p["sx"] - x0) <= 3000 and abs(p["sy"] - y0) <= 3000]
P = np.array([[p["sx"], p["sy"]] for p in allp])
rows = []
for (x, y, deq, ae, edge) in keep:
    dd = np.hypot(P[:, 0] - x, P[:, 1] - y)
    # nearest particle for which the detection would be a match (any size)
    ok = [(dd[i], i) for i, p in enumerate(allp) if dd[i] <= 0.5 * p["equivalent_diameter_nm"] + 5]
    if not ok:
        rows.append((deq, None))
    else:
        i = min(ok)[1]
        rows.append((deq, allp[i]))
cat = {}
for deq, p in rows:
    if p is None:
        k = "no particle"
    else:
        wanted = lo <= p["equivalent_diameter_nm"] <= hi and R["params"]["aspect"][0] <= p["asp"] <= R["params"]["aspect"][1]
        sz = p["equivalent_diameter_nm"]
        k = ("WANTED " if wanted else "unwanted ") + p["shape"] + (" asp>1.6" if p["asp"] > 1.6 else "") + (" small<lo" if sz < lo else (" big>hi" if sz > hi else ""))
    cat.setdefault(k, []).append((deq, p["equivalent_diameter_nm"] if p else 0))
for k, v in sorted(cat.items(), key=lambda kv: -len(kv[1])):
    a = np.array(v)
    print("%-40s n=%3d  det deq median %.0f   true deq median %.0f" % (k, len(v), np.median(a[:, 0]), np.median(a[:, 1])))
# ratio det/true for wanted
w = [(d, p["equivalent_diameter_nm"], p["shape"]) for d, p in rows if p is not None and lo <= p["equivalent_diameter_nm"] <= hi]
print("ratio det/true wanted: median %.2f  (10,90%%) %.2f %.2f" % (np.median([a / b for a, b, _ in w]), np.percentile([a / b for a, b, _ in w], 10), np.percentile([a / b for a, b, _ in w], 90)))
# population of all truth in window
from collections import Counter
print(Counter((p["shape"], lo <= p["equivalent_diameter_nm"] <= hi) for p in allp))
# missed wanted
miss = [p for i, p in enumerate(ps) if i not in used]
print("missed wanted:", Counter(p["shape"] for p in miss), "sizes median %.0f" % np.median([p["equivalent_diameter_nm"] for p in miss]))
