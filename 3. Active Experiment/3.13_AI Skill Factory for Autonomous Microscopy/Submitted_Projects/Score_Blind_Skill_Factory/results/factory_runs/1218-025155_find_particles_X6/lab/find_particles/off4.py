import pickle, math, time, importlib.util, sys, collections
import numpy as np
from scipy.spatial import cKDTree

LAB = "results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
z = np.load(LAB + "x1_tiles.npz")
a = z["b4096_3"].astype(float)
info = pickle.load(open(LAB + "x1_info.pkl", "rb"))
px = 1.35232677
cx, cy = info["last"]
n = a.shape[0]
th = math.radians(6.3)
M = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
Minv = np.linalg.inv(M)
ctr = np.array([(n - 1) / 2.0] * 2)
P = info["parts"]
T = np.array([[p["x"], p["y"]] for p in P])
tree = cKDTree(T)
inside = [p for p in P if all(60 < v < n - 60 for v in (M @ np.array([p["x"] - cx, p["y"] - cy]) / px + ctr))]
for (kl, kh, sm, fr) in [(3, 5, 2.0, 0.25), (3, 5, 3.0, 0.25), (2.5, 4.0, 3.0, 0.3), (2.5, 4.0, 4.0, 0.3), (2.0, 3.5, 4.0, 0.4)]:
    t0 = time.time()
    dets, sig = mod._detect(a, k_lo=kl, k_hi=kh, smooth=sm, frac=fr)
    dets = [d for d in dets if not d["border"]]
    W = np.array([px * (Minv @ (np.array([d["row"], d["col"]]) - ctr)) + np.array([cx, cy]) for d in dets])
    S = [mod._size_aspect(d, px) for d in dets]
    tr = cKDTree(W)
    d_tr, i_tr = tr.query(T)
    # per true particle (inside): detected within tolerance? measured size ratio
    rec = collections.defaultdict(lambda: [0, 0, []])
    for p in inside:
        dist, i = tr.query([p["x"], p["y"]])
        key = (p["shape"], 0 if p["deq"] < 15 else 1 if p["deq"] < 30 else 2)
        rec[key][0] += 1
        if dist <= 0.5 * p["deq"] + 5:
            rec[key][1] += 1
            rec[key][2].append((S[i][0] / p["deq"], S[i][1]))
    # unmatched detections
    nun = sum(1 for d_, _ in zip(*tree.query(W)) if False)
    dist_d, idx_d = tree.query(W)
    fp = sum(1 for k in range(len(W)) if dist_d[k] > 0.5 * P[idx_d[k]]["deq"] + 5)
    print("k %s sm %.1f fr %.2f: n %d (unmatched %d) sigma %.4f time %.1f" % ((kl, kh), sm, fr, len(dets), fp, sig, time.time() - t0))
    for key in sorted(rec):
        n_, h_, r_ = rec[key]
        if r_:
            rr = np.array(r_)
            print("   ", key, "n", n_, "hit", h_, "size ratio median %.2f  aspect median %.2f" % (np.median(rr[:, 0]), np.median(rr[:, 1])))
        else:
            print("   ", key, "n", n_, "hit", h_)
