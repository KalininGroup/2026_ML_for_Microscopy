"""Sweep selection rules on seed 257 kept candidates (try0 run, no rim veto). Grader matching replicated."""
import json, math, itertools
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
J = json.load(open(LAB + "exp70_s257.json"))
T = np.array(J["truth"]); W = np.array(J["wanted"])
Tw = T[W]
K = np.array(J["kept"])   # x y col row eq aspect z weak centrality n_views
lo, hi = J["params"]["size_nm"]

def score(pos):
    used = set(); tp = 0
    for x, y in pos:
        for i in range(len(Tw)):
            if i not in used and math.hypot(Tw[i, 0] - x, Tw[i, 1] - y) <= 0.5 * Tw[i, 2] + 5:
                used.add(i); tp += 1; break
    p = tp / len(pos) if len(pos) else 0; r = tp / len(Tw)
    f = 2 * p * r / (p + r) if p + r else 0
    return tp, len(pos), p, r, f

inside = (np.abs(K[:, 0]) < 1e9)
print("baseline-like: eq in [18,66], aspect>=2.4, nonweak ->", score(K[(K[:, 4] >= 18) & (K[:, 4] <= 66) & (K[:, 5] >= 2.4) & (K[:, 7] == 0)][:, :2]))
for lo_eff in (6, 8, 10, 12, 14, 16, 18):
    for amin in (2.4, 3.0, 3.5, 4.0):
        for zt in (5, 8, 10, 12):
            s = (K[:, 4] >= lo_eff) & (K[:, 4] <= 70) & (K[:, 5] >= amin) & (K[:, 7] == 0) & (K[:, 6] <= -zt)
            tp, n, p, r, f = score(K[s][:, :2])
            if f > 0.35:
                print("lo_eff %2d amin %.1f z %2d -> tp %3d n %4d P %.2f R %.2f F1 %.3f" % (lo_eff, amin, zt, tp, n, p, r, f))
