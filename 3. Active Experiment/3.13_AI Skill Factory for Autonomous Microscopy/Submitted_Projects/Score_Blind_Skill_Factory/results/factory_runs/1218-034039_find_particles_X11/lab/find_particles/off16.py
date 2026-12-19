import json, sys, math
import numpy as np
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1])
z = np.load(LAB + "h2_seed%d.npz" % seed, allow_pickle=True)
truth = json.loads(str(z["truth"])); out = json.loads(str(z["out"]))
x0, y0 = [float(v) for v in z["centre"]]
T = np.array([[p["x"], p["y"]] for p in truth]); TD = np.array([p["d"] for p in truth])
Tt = T[TD > 8]
tree = cKDTree(Tt)
Dt = np.array(out["all_detections"])
Dt = Dt[Dt[:, 4] > 8]
poses = np.array(out["tile_poses_nm"]) + np.array([x0, y0])
R = 400
for k, P in enumerate(poses):
    near = np.argmin(np.hypot(Dt[:, 0][:, None] - poses[:, 0][None, :], Dt[:, 1][:, None] - poses[:, 1][None, :]), axis=1) == k
    sel = Dt[near]
    vecs = []
    for x, y, d, a, zz in sel:
        for j in tree.query_ball_point([x, y], R):
            vecs.append((Tt[j][0] - x, Tt[j][1] - y))
    vecs = np.array(vecs)
    H, xe, ye = np.histogram2d(vecs[:, 0], vecs[:, 1], bins=40, range=[[-R, R], [-R, R]])
    i, j = np.unravel_index(np.argmax(H), H.shape)
    print("tile", k, "pose rel", np.round(P - np.array([x0, y0])).astype(int).tolist(), "n dets", len(sel), "residual peak at (%.0f, %.0f) count %d, median bin %.1f" % ((xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2, H[i, j], np.median(H)))
