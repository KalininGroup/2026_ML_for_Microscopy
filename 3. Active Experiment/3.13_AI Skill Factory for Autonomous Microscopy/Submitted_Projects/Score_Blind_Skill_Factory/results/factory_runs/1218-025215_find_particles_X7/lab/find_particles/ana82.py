"""Which image feature separates true from false among the relaxed selection? seed 257 (try0 run)."""
import json, math
import numpy as np
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
J = json.load(open(LAB + "exp70_s257.json"))
T = np.array(J["truth"]); W = np.array(J["wanted"]); Tw = T[W]
K = np.array(J["kept"])   # x y col row eq aspect z weak centrality n_views
D = np.array(J["dets"]); keys = J["keys"]
s = (K[:, 4] >= 12) & (K[:, 4] <= 70) & (K[:, 5] >= 3.0) & (K[:, 7] == 0) & (K[:, 6] <= -6)
S = K[s]
tw = cKDTree(Tw[:, :2])
d, i = tw.query(S[:, :2])
good = d <= 0.5 * Tw[i, 2] + 5
print("selected", len(S), "good", good.sum(), "P", good.mean())
for name, col in (("n_views", 9), ("z", 6), ("eq", 4), ("aspect", 5), ("centrality", 8)):
    v = S[:, col]
    qs = np.percentile(v, [0, 20, 40, 60, 80, 100])
    print(name)
    for a, b in zip(qs[:-1], qs[1:]):
        m = (v >= a) & (v <= b)
        print("   [%.2f, %.2f] n %d P %.2f" % (a, b, m.sum(), good[m].mean() if m.any() else 0))
for nv in (1, 2, 3, 4, 5):
    m = S[:, 9] == nv
    print("n_views", nv, m.sum(), "P %.2f" % (good[m].mean() if m.any() else 0))
