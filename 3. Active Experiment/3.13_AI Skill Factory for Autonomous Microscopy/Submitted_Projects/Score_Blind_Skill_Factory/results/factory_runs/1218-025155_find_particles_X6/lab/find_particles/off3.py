import pickle, math, time, importlib.util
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
t0 = time.time()
dets, sig = mod._detect(a)
print("detect time %.1f s, n %d, sigma %.4f" % (time.time() - t0, len(dets), sig))
th = math.radians(6.3)
M = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
Minv = np.linalg.inv(M)
ctr = np.array([(n - 1) / 2.0] * 2)
P = info["parts"]
T = np.array([[p["x"], p["y"]] for p in P])
tree = cKDTree(T)
rows = []
for d in dets:
    if d["border"]:
        continue
    w = px * (Minv @ (np.array([d["row"], d["col"]]) - ctr)) + np.array([cx, cy])
    deq, asp = mod._size_aspect(d, px)
    dist, i = tree.query(w)
    p = P[i]
    rows.append((p["shape"], p["deq"], deq, asp, dist <= 0.5 * p["deq"] + 5))
print("dets", len(rows), "matched", sum(r[4] for r in rows))
for shape in ("sphere", "cube", "rod"):
    r = [x for x in rows if x[0] == shape and x[4]]
    if not r:
        continue
    t = np.array([x[1] for x in r]); m_ = np.array([x[2] for x in r]); asp = np.array([x[3] for x in r])
    print(shape, len(r), "meas/true deq median %.2f p10 %.2f p90 %.2f" % (np.median(m_ / t), *np.percentile(m_ / t, [10, 90])),
          "aspect pct 10/50/90", np.percentile(asp, [10, 50, 90]).round(2))
# recall by class (any detection)
W = np.array([px * (Minv @ (np.array([d["row"], d["col"]]) - ctr)) + np.array([cx, cy]) for d in dets])
tr = cKDTree(W)
import collections
res = collections.defaultdict(lambda: [0, 0])
for p in P:
    q = M @ np.array([p["x"] - cx, p["y"] - cy]) / px + ctr
    if not (60 < q[0] < n - 60 and 60 < q[1] < n - 60):
        continue
    dist, i = tr.query([p["x"], p["y"]])
    key = (p["shape"], 0 if p["deq"] < 15 else 1 if p["deq"] < 30 else 2)
    res[key][0] += 1
    res[key][1] += int(dist <= 0.5 * p["deq"] + 5)
print("recall:", {k: tuple(v) for k, v in sorted(res.items())})
