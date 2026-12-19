"""g3: score the saved g2 runs (size window only; aspect of truth not stored)."""
import pickle, math
import numpy as np

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
for seed in (172, 277):
    D = pickle.load(open(LAB + "g2_%d.pkl" % seed, "rb"))
    r = D["res"]; pos = np.array(r["positions_nm"]); T = D["T"]
    lo, hi = D["params"]["size_nm"]
    tw = T[(T[:, 2] >= lo) & (T[:, 2] <= hi)]
    used = set(); tp = 0
    for x, y in pos:
        for i, p in enumerate(tw):
            if i not in used and math.hypot(p[0] - x, p[1] - y) <= 0.5 * p[2] + 5:
                used.add(i); tp += 1
                break
    P = tp / len(pos); R = tp / len(tw)
    print(seed, "found", len(pos), "true(size only)", len(tw), "matched", tp, "P %.2f R %.2f F1 %.2f" % (P, R, 2 * P * R / (P + R)))
