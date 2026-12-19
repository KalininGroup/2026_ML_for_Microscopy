import json, sys, math
import numpy as np
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1])
z = np.load(LAB + "h2_seed%d.npz" % seed, allow_pickle=True)
truth = json.loads(str(z["truth"])); out = json.loads(str(z["out"]))
x0, y0 = [float(v) for v in z["centre"]]
T = np.array([[p["x"], p["y"]] for p in truth]); TD = np.array([p["d"] for p in truth])
Dt = np.array(out["all_detections"])
tree = cKDTree(T[TD > 5])
dd, _ = tree.query(Dt[:, :2])
rad = np.hypot(Dt[:, 0] - x0, Dt[:, 1] - y0)
chance = len(T) * math.pi * 15 ** 2 / 36e6
print("seed", seed, "n det", len(Dt), "chance level within 15 nm: %.2f" % chance)
for r0, r1 in ((0, 700), (700, 1500), (1500, 2500), (2500, 3500), (3500, 5000)):
    s = (rad >= r0) & (rad < r1)
    if s.sum():
        print("radius %4d-%4d nm: n %4d, frac within 15 nm of a truth %.2f, median NN dist %.1f" % (r0, r1, s.sum(), np.mean(dd[s] < 15), np.median(dd[s])))
tp = np.array(out["tile_poses_nm"]) - np.array([x0, y0])
print("tile poses rel", np.round(tp).astype(int).tolist())
# strong dets in the centre disc: residual vector to nearest truth
s = (rad < 700) & (Dt[:, 4] > 12)
tt = T[TD > 5]
_, jj = tree.query(Dt[s][:, :2])
res = tt[jj] - Dt[s][:, :2]
print("centre strong dets", s.sum(), "median residual", np.median(res, axis=0), "frac<15nm", np.mean(np.hypot(res[:, 0], res[:, 1]) < 15))
