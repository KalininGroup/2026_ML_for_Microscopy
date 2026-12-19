import json, sys, math
import numpy as np
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1])
z = np.load(LAB + "h2_seed%d.npz" % seed, allow_pickle=True)
truth = json.loads(str(z["truth"])); out = json.loads(str(z["out"])); params = json.loads(str(z["params"]))
T = np.array([[p["x"], p["y"]] for p in truth]); TD = np.array([p["d"] for p in truth]); TA = np.array([p["asp"] for p in truth])
Dt = np.array(out["all_detections"])  # x, y, d, asp, z
print(params, "n det", len(Dt), "n truth", len(T))
x0, y0 = [float(v) for v in z["centre"]]
strong = Dt[(Dt[:, 4] > 12) & (Dt[:, 2] > 25)]
print("strong dets", len(strong))
tree = cKDTree(T)
# global shift histogram: for each strong det, vectors to all truth within 150 nm
vecs = []
for x, y, d, a, zz in strong:
    for j in tree.query_ball_point([x, y], 150):
        if 0.6 < TD[j] / d < 1.6:
            vecs.append((T[j][0] - x, T[j][1] - y))
vecs = np.array(vecs)
H, xe, ye = np.histogram2d(vecs[:, 0], vecs[:, 1], bins=30, range=[[-150, 150], [-150, 150]])
i, j = np.unravel_index(np.argmax(H), H.shape)
print("global residual histogram peak at dx~%.0f dy~%.0f (count %d, median count %.1f)" % ((xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2, H[i, j], np.median(H)))
# residual field by position: cells 3x3
tp = np.array(out["tile_poses_nm"])
print("tile poses", np.round(tp - np.array([x0, y0])).tolist())
edges = np.linspace(-3000, 3000, 4)
for iy in range(3):
    row = []
    for ix in range(3):
        sel = strong[(strong[:, 0] - x0 >= edges[ix]) & (strong[:, 0] - x0 < edges[ix + 1]) & (strong[:, 1] - y0 >= edges[iy]) & (strong[:, 1] - y0 < edges[iy + 1])]
        r = []
        for x, y, d, a, zz in sel:
            for j in tree.query_ball_point([x, y], 120):
                if 0.6 < TD[j] / d < 1.6:
                    r.append((T[j][0] - x, T[j][1] - y))
        r = np.array(r)
        if len(r) > 5:
            hh, xe2, ye2 = np.histogram2d(r[:, 0], r[:, 1], bins=24, range=[[-120, 120], [-120, 120]])
            a_, b_ = np.unravel_index(np.argmax(hh), hh.shape)
            row.append("(%4.0f,%4.0f|n%3d,pk%2d)" % ((xe2[a_] + xe2[a_ + 1]) / 2, (ye2[b_] + ye2[b_ + 1]) / 2, len(sel), hh[a_, b_]))
        else:
            row.append("(  -  ,  -  |n%3d)" % len(sel))
    print("y cell %d:" % iy, " ".join(row))
# fraction of strong detections within tolerance at identity
dd, jj = tree.query(strong[:, :2])
print("strong: NN dist median %.1f nm; frac within 20nm %.2f" % (np.median(dd), np.mean(dd < 20)))
dd2, jj2 = tree.query(Dt[:, :2])
print("all dets: frac within 20 nm of a truth %.2f (truth density-based chance ~ %.2f)" % (np.mean(dd2 < 20), len(T) * math.pi * 20 ** 2 / 36e6))
