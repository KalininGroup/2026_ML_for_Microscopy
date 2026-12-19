"""h4: what does the in-run e calibration (work vs near-focus ref pairs) consist of? compare with truth."""
import sys, pickle, math, importlib.util
import numpy as np

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s2", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try2/skill.py")
s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
seed = int(sys.argv[1])
D = pickle.load(open(LAB + "h1_%d.pkl" % seed, "rb"))
res = D["res"]; M = np.array(res["image_to_stage"]); px = res["pixel_nm"] * 1e-9; pxn = px * 1e9
x0, y0 = res["x0y0"]; n = 1024
T = D["T"]
for p in T:
    v = np.array([p["x"] - x0 * 1e9, p["y"] - y0 * 1e9])
    p["pix"] = v @ np.linalg.inv(M) / pxn + (n - 1) / 2
P = np.array([p["pix"] for p in T])
W = s2._detect(D["preps"][0].astype(float), px)
R = s2._detect(D["preps"][1].astype(float), px)
print("seed", seed, "n work", len(W), "n ref", len(R))
Wa = np.array([w[:6] for w in W]); Ra = np.array([r[:6] for r in R])
rows = []
for q in Ra:
    if q[2] < 2 * pxn or q[3] / max(q[4], 1e-6) > 1.6:
        continue
    dist = np.hypot(Wa[:, 0] - q[0], Wa[:, 1] - q[1]); j = int(np.argmin(dist))
    if dist[j] > 1.5 or Wa[j, 3] / max(Wa[j, 4], 1e-6) > 1.6:
        continue
    dt = np.hypot(P[:, 0] - q[0], P[:, 1] - q[1]); k = int(np.argmin(dt))
    if dt[k] < 6:
        t = T[k]; lab = t["shape"]; eq = t["eqd"]
    else:
        lab = "none"; eq = np.nan
    rows.append((lab, eq, Wa[j, 2], q[2], Wa[j, 5], Wa[j, 2] - q[2]))
import collections
by = collections.defaultdict(list)
for r in rows:
    by[r[0]].append(r)
print("pairs", len(rows))
for k, v in by.items():
    a = np.array([[x[1], x[2], x[3], x[4], x[5]] for x in v])
    print("%-7s n=%3d med eqd %5.1f | dA_work %5.1f dA_ref %5.1f diff med %5.1f IQR %4.1f | dark med %.1f | work-eqd %5.1f ref-eqd %5.1f" % (
        k, len(v), np.nanmedian(a[:, 0]), np.median(a[:, 1]), np.median(a[:, 2]), np.median(a[:, 4]), np.subtract(*np.percentile(a[:, 4], [75, 25])), np.median(a[:, 3]),
        np.nanmedian(a[:, 1] - a[:, 0]), np.nanmedian(a[:, 2] - a[:, 0])))
