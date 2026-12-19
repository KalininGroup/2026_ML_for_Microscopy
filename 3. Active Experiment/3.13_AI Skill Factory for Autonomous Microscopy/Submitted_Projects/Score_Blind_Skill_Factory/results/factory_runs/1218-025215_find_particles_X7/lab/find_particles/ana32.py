import json, math, sys
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 175
p0 = np.array([253.12003936, 105.38403507])
d = json.load(open(LAB + "exp30_s%d.json" % seed))
T = np.array(d["truth"])
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
W = T[(T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= alo) & (T[:, 3] <= ahi)]
keys = d["keys"]
C = np.array(d["cands"])
K = {k: C[:, i] for i, k in enumerate(keys)}
sel = (K["eq"] >= lo) & (K["eq"] <= hi) & (K["weak"] < 0.5) & (K["aspect"] <= 1.25 * ahi)
print("selected", sel.sum())


def score(theta, sel_mask, sx=1.0):
    ca, sa = math.cos(theta), math.sin(theta)
    q = C[sel_mask][:, :2] - p0
    x = p0[0] + sx * (ca * q[:, 0] - sa * q[:, 1])
    y = p0[1] + sx * (sa * q[:, 0] + ca * q[:, 1])
    used = set(); tp = 0
    for xi, yi in zip(x, y):
        for i in range(len(W)):
            if i not in used and math.hypot(W[i, 0] - xi, W[i, 1] - yi) <= 0.5 * W[i, 2] + 5:
                used.add(i); tp += 1; break
    return tp, len(x)

for th in np.arange(-0.016, 0.0001, 0.002):
    tp, n = score(th, sel)
    print("theta %.4f rad (%.2f deg): matched %d of %d returned, %d wanted -> prec %.2f rec %.2f" % (th, math.degrees(th), tp, n, len(W), tp / n, tp / len(W)))
# also all candidates regardless of size: matched wanted
allm = np.ones(len(C), dtype=bool)
for th in (0.0, -0.0113):
    print("all-cands theta", th, score(th, allm))
