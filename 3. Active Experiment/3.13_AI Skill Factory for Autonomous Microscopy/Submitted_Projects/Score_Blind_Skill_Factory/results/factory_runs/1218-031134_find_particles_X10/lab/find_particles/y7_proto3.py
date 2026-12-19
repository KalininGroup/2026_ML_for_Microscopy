"""Prototype 3: size from the radius of gyration of band-pass fringe energy in a local window."""
import importlib.util, pickle, sys, math
import numpy as np
from scipy import ndimage as ndi
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try2", ROOT + "loop2/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1]); idx = int(sys.argv[2])
d = pickle.load(open(LAB + "y3_focus_%d.pkl" % seed, "rb"))
lo, hi = d["params"]["size_nm"]
amin, amax = d["params"]["aspect"]
inv = np.linalg.inv(np.array([[0.1086, 0.9941], [0.9941, -0.1086]]))
r = d["rec"][idx]
a = r["data"].astype(float); pix = r["pix"]; n = a.shape[0]
c = mod._flat(a, pix)
parts = d["particles"]
Pq = np.array([inv @ np.array([p["x"] - d["start"][0], p["y"] - d["start"][1]]) / pix + (n - 1) / 2.0 for p in parts])
inside = (Pq.min(axis=1) > 30) & (Pq.max(axis=1) < n - 31)
want = [i for i, p in enumerate(parts) if inside[i] and lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax]
bp = ndi.gaussian_filter(c, 1.0) - ndi.gaussian_filter(c, 4.0)
E = bp ** 2
se = float(np.clip(0.25 * lo / pix, 1.2, 4.0))
S = ndi.gaussian_filter(E, se)
E1 = ndi.gaussian_filter(E, 0.8)
med = np.median(S); mad = 1.4826 * np.median(np.abs(S - med))
z = (S - med) / mad
pk = (z == ndi.maximum_filter(z, size=int(max(5, 0.8 * lo / pix)))) & (z > 6)
ys, xs = np.nonzero(pk)
bgE = np.median(E1)
print("peaks", len(ys))
for Rn, mode in [(60.0, "gy"), (80.0, "gy"), (60.0, "r90")]:
    R = Rn / pix
    rows = []
    for y, x in zip(ys, xs):
        if min(x, y, n - 1 - x, n - 1 - y) < 30:
            continue
        w = int(R) + 2
        y0, y1, x0, x1 = y - w, y + w + 1, x - w, x + w + 1
        sub = E1[y0:y1, x0:x1] - bgE
        gy, gx = np.mgrid[y0:y1, x0:x1]
        # refine centre by energy centroid within R
        for _ in range(2):
            rr = np.hypot(gx - x, gy - y)
            wgt = np.where(rr <= R, np.maximum(sub, 0), 0.0)
            if wgt.sum() <= 0:
                break
            x = (wgt * gx).sum() / wgt.sum(); y = (wgt * gy).sum() / wgt.sum()
        rr = np.hypot(gx - x, gy - y)
        wgt = np.where(rr <= R, np.maximum(sub, 0), 0.0)
        if wgt.sum() <= 0:
            continue
        if mode == "gy":
            rg = math.sqrt((wgt * rr ** 2).sum() / wgt.sum()) * pix
            val = rg
        else:
            o = np.argsort(rr.ravel()); cs = np.cumsum(wgt.ravel()[o]) / wgt.sum()
            val = rr.ravel()[o][np.searchsorted(cs, 0.9)] * pix
        dd = np.hypot(Pq[:, 0] - x, Pq[:, 1] - y) * pix
        j = int(np.argmin(dd)); p = parts[j]
        rows.append({"x": x, "y": y, "val": val, "near": dd[j] <= 0.5 * p["eqd"] + 5, "t": p["eqd"], "ta": p["asp"], "j": j})
    nr = [q for q in rows if q["near"]]
    print(mode, "R", Rn, "ndet", len(rows), "near", len(nr))
    for t_lo, t_hi in ((10, 25), (25, 33), (33, 40), (40, 48), (48, 60), (60, 90), (90, 130)):
        s = np.array([[q["t"], q["val"]] for q in nr if t_lo <= q["t"] < t_hi])
        if len(s):
            print("   true eqd %3d-%3d n %3d  val pct10/50/90 %s" % (t_lo, t_hi, len(s), np.percentile(s[:, 1], [10, 50, 90]).round(1)))
