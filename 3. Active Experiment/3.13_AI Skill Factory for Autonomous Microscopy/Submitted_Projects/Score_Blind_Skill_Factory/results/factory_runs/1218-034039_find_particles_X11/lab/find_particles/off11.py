import json, sys, math
import numpy as np
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1])
z = np.load(LAB + "h2_seed%d.npz" % seed, allow_pickle=True)
truth = json.loads(str(z["truth"])); out = json.loads(str(z["out"])); params = json.loads(str(z["params"]))
T = np.array([[p["x"], p["y"]] for p in truth]); TD = np.array([p["d"] for p in truth]); TA = np.array([p["asp"] for p in truth])
x0, y0 = [float(v) for v in z["centre"]]
lo, hi = params["size_nm"]; al, ah = params["aspect"]
W = (TD >= lo) & (TD <= hi) & (TA >= al) & (TA <= ah)
Tw, Dw = T[W], TD[W]
pos = np.array(out["positions_nm"])
print(params, "found", len(pos), "wanted", len(Tw))
tree = cKDTree(Tw)
dist, j = tree.query(pos)
tp = dist <= 0.5 * Dw[j] + 5
print("overall precision", tp.mean())
edges = np.linspace(-3000, 3000, 4)
for iy in range(3):
    row = []
    for ix in range(3):
        sel = (pos[:, 0] - x0 >= edges[ix]) & (pos[:, 0] - x0 < edges[ix + 1]) & (pos[:, 1] - y0 >= edges[iy]) & (pos[:, 1] - y0 < edges[iy + 1])
        # mean residual vector to nearest wanted truth
        res = Tw[j[sel]] - pos[sel]
        near = dist[sel] < 80
        row.append("n%3d prec %.2f nearres(%4.0f,%4.0f)" % (sel.sum(), tp[sel].mean() if sel.sum() else 0, np.median(res[near, 0]) if near.sum() else 0, np.median(res[near, 1]) if near.sum() else 0))
    print("y cell", iy, " | ".join(row))
# truth wanted vs all detections: recall
Dt = np.array(out["all_detections"])
dt = cKDTree(Dt[:, :2])
d2, _ = dt.query(Tw)
print("wanted truth with any detection within tolerance: %.2f" % np.mean(d2 <= 0.5 * Dw + 5))
