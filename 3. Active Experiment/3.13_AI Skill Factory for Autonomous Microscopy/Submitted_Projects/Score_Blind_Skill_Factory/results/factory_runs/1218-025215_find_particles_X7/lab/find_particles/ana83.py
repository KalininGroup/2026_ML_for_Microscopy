import json, math
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
J = json.load(open(LAB + "exp70_s257.json"))
T = np.array(J["truth"]); W = np.array(J["wanted"]); Tw = T[W]
K = np.array(J["kept"])   # x y col row eq aspect z weak centrality n_views
def score(pos):
    used = set(); tp = 0
    for x, y in pos:
        for i in range(len(Tw)):
            if i not in used and math.hypot(Tw[i, 0] - x, Tw[i, 1] - y) <= 0.5 * Tw[i, 2] + 5:
                used.add(i); tp += 1; break
    p = tp / len(pos) if len(pos) else 0; r = tp / len(Tw)
    return tp, len(pos), p, r, (2 * p * r / (p + r) if p + r else 0)
for lo_eff in (13.4, 14):
    for amin in (2.4, 3.0, 3.5):
        for zt in (5, 8):
            for nv in (1, 2, 3):
                s = (K[:, 4] >= lo_eff) & (K[:, 4] <= 75) & (K[:, 5] >= amin) & (K[:, 7] == 0) & (K[:, 6] <= -zt) & (K[:, 9] >= nv)
                tp, n, p, r, f = score(K[s][:, :2])
                print("lo %.1f amin %.1f z %d nv>=%d -> tp %3d n %4d P %.2f R %.2f F1 %.3f" % (lo_eff, amin, zt, nv, tp, n, p, r, f))
