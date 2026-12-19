"""Prototype 4: square-outline matched filter on fringe energy -> side estimate; compare with the true side."""
import importlib.util, pickle, sys, math, time
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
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
inside = (Pq.min(axis=1) > 40) & (Pq.max(axis=1) < n - 41)
want = [i for i, p in enumerate(parts) if inside[i] and lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax]
bp = ndi.gaussian_filter(c, 1.0) - ndi.gaussian_filter(c, 4.0)
E = bp ** 2
se = float(np.clip(0.25 * lo / pix, 1.2, 4.0))
S = ndi.gaussian_filter(E, se)
E1 = ndi.gaussian_filter(E, 0.8)
bgE = np.median(E1)
E1 = E1 - bgE
med = np.median(S); mad = 1.4826 * np.median(np.abs(S - med))
z = (S - med) / mad
pk = (z == ndi.maximum_filter(z, size=int(max(5, 0.8 * lo / pix)))) & (z > 6)
ys, xs = np.nonzero(pk)
# templates
half = int(round(0.9 * hi / pix / 2.0)) + 4
half = min(half, 36)
W = 2 * half + 1
gy, gx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
sizes_nm = np.arange(0.8 * lo, 1.0 * hi + 1, 3.0 if lo >= 30 else 2.0) / 1.2407     # cube sides (nm)
angles = np.deg2rad(np.arange(0, 90, 15))
T = []
meta = []
for sn in sizes_nm:
    s_px = sn / pix
    for th in angles:
        u = gx * math.cos(th) + gy * math.sin(th)
        v = -gx * math.sin(th) + gy * math.cos(th)
        dist = np.maximum(np.abs(u), np.abs(v)) - s_px / 2.0
        t = np.exp(-dist ** 2 / (2 * 1.3 ** 2))
        t = t * (np.hypot(gx, gy) <= s_px * 0.9 + 4)
        t = t - t[np.hypot(gx, gy) <= s_px * 0.9 + 4].mean() * (np.hypot(gx, gy) <= s_px * 0.9 + 4)
        T.append(t[::-1, ::-1]); meta.append((sn, th))
T = np.array(T)
print("templates", len(T), "half", half, "peaks", len(ys))
t0 = time.time()
rows = []
for y, x in zip(ys, xs):
    if min(x, y, n - 1 - x, n - 1 - y) < half + 4:
        continue
    win = E1[y - half - 3:y + half + 4, x - half - 3:x + half + 4]
    best = (-1, None)
    for t, (sn, th) in zip(T, meta):
        cc = fftconvolve(win, t, mode="valid")           # (7, 7) shifts
        nrm = math.sqrt((t ** 2).sum())
        sc = cc.max() / (nrm + 1e-12)
        if sc > best[0]:
            best = (sc, sn, th, np.unravel_index(int(np.argmax(cc)), cc.shape))
    sc, sn, th, sh = best
    dd = np.hypot(Pq[:, 0] - x, Pq[:, 1] - y) * pix
    j = int(np.argmin(dd)); p = parts[j]
    rows.append({"x": x, "y": y, "sc": sc, "a": sn, "near": dd[j] <= 0.5 * p["eqd"] + 5, "t": p["eqd"], "ta": p["size"].get("a"), "j": j})
print("time %.1fs" % (time.time() - t0))
nr = [q for q in rows if q["near"] and q["ta"] is not None]
A = np.array([[q["ta"], q["a"], q["sc"]] for q in nr])
print("cubes near:", len(nr), " corr(true a, est a) = %.2f" % np.corrcoef(A[:, 0], A[:, 1])[0, 1])
for t_lo, t_hi in ((16, 26), (26, 32), (32, 36), (36, 42), (42, 50), (50, 70)):
    s = A[(A[:, 0] >= t_lo) & (A[:, 0] < t_hi)]
    if len(s):
        print("   true a %2d-%2d n %3d  est a pct10/50/90 %s  score med %.2f" % (t_lo, t_hi, len(s), np.percentile(s[:, 1], [10, 50, 90]).round(1), np.median(s[:, 2])))
