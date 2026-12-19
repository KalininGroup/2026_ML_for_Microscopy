import pickle, math, time, importlib.util
import numpy as np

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
inside = [p for p in P if all(60 < v < n - 60 for v in (M @ np.array([p["x"] - cx, p["y"] - cy]) / px + ctr))]
t0 = time.time()
dets, sig = mod._detect_multi(a, px)
print("multi time %.1f n %d sigma %.4f" % (time.time() - t0, len(dets), sig))
pos = [(px * (Minv @ (np.array([d["row"], d["col"]]) - ctr)) + np.array([cx, cy]), d["deq"], d["asp"]) for d in dets if not d["border"]]
for lo in (10, 20, 40):
    for asp in ((1.0, 1.6), (3.0, 50.0)):
        el = asp[0] >= 2.0
        lo_d = (0.6 if el else 0.9) * lo
        hi_d = (1.5 if el else 1.1) * lo * 3
        lo_a = 2.0 if el else 0.0
        hi_a = 1e9 if el else min(2.0, 1.3 * asp[1])
        want = [p for p in inside if lo <= p["deq"] <= 3 * lo and asp[0] <= p["asp"] <= asp[1]]
        ret = [w for w, deq, a_ in pos if lo_d <= deq <= hi_d and lo_a <= a_ <= hi_a]
        used, tp = set(), 0
        for w in ret:
            for i, p in enumerate(want):
                if i not in used and math.hypot(p["x"] - w[0], p["y"] - w[1]) <= 0.5 * p["deq"] + 5:
                    used.add(i); tp += 1
                    break
        pr = tp / len(ret) if ret else 0.0
        rc = tp / len(want) if want else 1.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        print("size", (lo, 3 * lo), "asp", asp, "want", len(want), "ret", len(ret), "tp", tp, "P %.2f R %.2f F1 %.2f" % (pr, rc, f1))
