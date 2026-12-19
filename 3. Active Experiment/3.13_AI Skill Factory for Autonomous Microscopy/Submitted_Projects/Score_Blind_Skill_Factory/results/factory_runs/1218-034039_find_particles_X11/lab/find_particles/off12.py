import json, sys, math
import numpy as np
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1])
z = np.load(LAB + "h2_seed%d.npz" % seed, allow_pickle=True)
truth = json.loads(str(z["truth"])); out = json.loads(str(z["out"])); params = json.loads(str(z["params"]))
T = np.array([[p["x"], p["y"]] for p in truth]); TD = np.array([p["d"] for p in truth]); TA = np.array([p["asp"] for p in truth]); TS = np.array([p["shape"] for p in truth])
lo, hi = params["size_nm"]; al, ah = params["aspect"]
Dt = np.array(out["all_detections"])
tree = cKDTree(T)
W = (TD >= lo) & (TD <= hi) & (TA >= al) & (TA <= ah)
sel = [d for d in Dt if lo * 0.8 <= d[2] <= hi * 1.2 and ((ah < 2 and d[3] <= 2.0) or (al >= 2 and d[3] >= 2.2))]
print(params, "n all", len(Dt), "n sel-like", len(sel))
cnt = {}
for x, y, d, a, zz in sel:
    dist, j = tree.query([x, y])
    key = (TS[j] if dist < 15 else "none", "wanted" if (dist < 15 and W[j]) else "unwanted")
    cnt.setdefault(key, []).append((d, TD[j] if dist < 15 else 0, zz))
for k, v in sorted(cnt.items()):
    v = np.array(v)
    print(k, "n", len(v), "d_est med %.1f, d_true med %.1f, z med %.1f" % (np.median(v[:, 0]), np.median(v[:, 1]), np.median(v[:, 2])))
