"""offline: what are the false positives / misses of a rule (seed 278)?"""
import sys, math, pickle
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles")
import h1
path = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 278
o = h1.run(path, seeds=(seed,))
sc, dt, res = o[seed]
pk = pickle.load(open(h1.LAB + "exp1_%d.pkl" % seed, "rb"))
det = np.array(res["detections"])
lo, hi = pk["params"]["size_nm"]; alo, ahi = pk["params"]["aspect"]
x, y, eqd, a, de, area, l, w, fill, dep, dmean, dmed = det.T
pxn = res["pixel_nm"]
ref = (a >= 3.5) & (fill >= 0.6) & (w >= 3 * pxn) & (eqd >= 0.6 * lo)
dp = np.abs(dep)
kref = np.median(dp[ref] / w[ref]); cm = np.median(eqd[ref] / (area[ref] * dp[ref]) ** (1 / 3))
Dm = cm * (area * dp) ** (1 / 3)
t = np.clip(kref * w / np.maximum(dp, 1e-9), 0.15, 1)
print("kref %.3f cm %.3f n_ref %d" % (kref, cm, ref.sum()))
P = pk["particles"]
px_ = np.array([p["x"] for p in P]); py_ = np.array([p["y"] for p in P])
want = [i for i, p in enumerate(P) if lo <= p["D"] <= hi and alo <= p["a"] <= ahi]
elong = (a >= 1.4) & (fill >= 0.55) & (w >= 3 * pxn)
De = np.where(t >= 0.92, eqd, Dm)
sel = elong & (De >= lo) & (De <= hi) & (a >= alo / 1.2)
print("selected", sel.sum())
print("FALSE / TRUE selected: measured (eqd, Dm, t, a, l, w, fill) | nearest true particle (shape, D, cb)")
for i in np.nonzero(sel)[0]:
    d = np.hypot(px_ - x[i], py_ - y[i])
    j = int(np.argmin(d))
    p = P[j]
    cb = abs(p["raw"]["orientation_matrix"][2][2])
    ok = j in want and d[j] <= 0.5 * p["D"] + 5
    print("%s eqd %5.1f Dm %5.1f t %.2f a %4.2f l %5.1f w %5.1f fill %.2f | dist %5.1f %s D %5.1f cb %.2f wanted=%s" % ("TRUE " if ok else "FALSE", eqd[i], Dm[i], t[i], a[i], l[i], w[i], fill[i], d[j], p["raw"]["shape"], p["D"], cb, j in want))
