import json, sys, math
import numpy as np
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1])
z = np.load(LAB + "h2_seed%d.npz" % seed, allow_pickle=True)
truth = json.loads(str(z["truth"])); out = json.loads(str(z["out"]))
T = np.array([[p["x"], p["y"]] for p in truth]); TD = np.array([p["d"] for p in truth])
Dt = np.array(out["all_detections"])
x0, y0 = [float(v) for v in z["centre"]]
Dt = Dt[Dt[:, 4] > 8]
tree = cKDTree(T[TD > 8])
Tt = T[TD > 8]
print("dets", len(Dt), "truth", len(Tt))
edges = np.linspace(-3000, 3000, 4)
for iy in range(3):
    row = []
    for ix in range(3):
        sel = Dt[(Dt[:, 0] - x0 >= edges[ix]) & (Dt[:, 0] - x0 < edges[ix + 1]) & (Dt[:, 1] - y0 >= edges[iy]) & (Dt[:, 1] - y0 < edges[iy + 1])]
        r = []
        for x, y, d, a, zz in sel:
            for j in tree.query_ball_point([x, y], 100):
                r.append((Tt[j][0] - x, Tt[j][1] - y))
        r = np.array(r)
        hh, xe2, ye2 = np.histogram2d(r[:, 0], r[:, 1], bins=20, range=[[-100, 100], [-100, 100]])
        a_, b_ = np.unravel_index(np.argmax(hh), hh.shape)
        row.append("(%4.0f,%4.0f|n%3d,pk%2d/med%.1f)" % ((xe2[a_] + xe2[a_ + 1]) / 2, (ye2[b_] + ye2[b_ + 1]) / 2, len(sel), hh[a_, b_], np.median(hh)))
    print("y cell %d:" % iy, " ".join(row))
# size ratio stats among those with a very close truth neighbour (<12nm)
dd, jj = tree.query(Dt[:, :2])
ok = dd < 12
print("frac of dets within 12 nm of a truth: %.2f" % ok.mean())
