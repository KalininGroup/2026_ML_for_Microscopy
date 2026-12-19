import json, sys, math
import numpy as np
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1])
z = np.load(LAB + "h2_seed%d.npz" % seed, allow_pickle=True)
truth = json.loads(str(z["truth"])); out = json.loads(str(z["out"])); params = json.loads(str(z["params"]))
x0, y0 = [float(v) for v in z["centre"]]
T = np.array([[p["x"], p["y"]] for p in truth]); TD = np.array([p["d"] for p in truth]); TA = np.array([p["asp"] for p in truth])
lo, hi = params["size_nm"]; al, ah = params["aspect"]
W = (TD >= lo) & (TD <= hi) & (TA >= al) & (TA <= ah) & (np.abs(T[:, 0] - x0) <= 3000) & (np.abs(T[:, 1] - y0) <= 3000)
Tw, Dw = T[W], TD[W]
wt = cKDTree(Tw)
Dt = np.array(out["all_detections"])
for zt in (5, 8, 10, 12, 15, 20, 30):
    for LOF, HIF in ((0.8, 1.2),):
        sel = [d for d in Dt if d[4] >= zt and lo * LOF <= d[2] <= hi * HIF and ((ah < 2 and d[3] <= 2.0) or (al >= 2 and d[3] >= 2.2))]
        tp = 0; used = set()
        for x, y, d, a, zz in sel:
            dist, j = wt.query([x, y])
            if dist <= 0.5 * Dw[j] + 5 and j not in used:
                tp += 1; used.add(j)
        prec = tp / max(len(sel), 1); rec = tp / max(len(Tw), 1)
        print("seed", seed, "z>=", zt, "sel", len(sel), "tp", tp, "wanted", len(Tw), "prec %.2f rec %.2f F1 %.2f" % (prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)))
