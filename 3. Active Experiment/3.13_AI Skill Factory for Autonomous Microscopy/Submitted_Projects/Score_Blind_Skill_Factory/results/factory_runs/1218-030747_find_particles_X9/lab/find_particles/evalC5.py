import json, math, sys, importlib.util
import numpy as np
import warnings
warnings.filterwarnings("ignore")
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", "results/factory_runs/1218-030747_find_particles_X9/loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

P = np.load(LAB + "A_s51_particles.npy")
meta = json.load(open(LAB + "A_s51_meta.json"))
A = np.array([[0.1085, 0.9941], [0.9941, -0.1085]])
cx0, cy0 = meta["truth"]["centre_nm"]
ox, oy = meta["truth"]["offset_nm"]
c = (cx0 + ox, cy0 + oy)
d = np.load(LAB + "tile_s51_1024_c.npy")
px = 2.936
n = d.shape[0]
off = (A @ (P[:, :2] - np.array(c)).T).T
col = off[:, 0] / px + (n - 1) / 2
row = off[:, 1] / px + (n - 1) / 2
m = 30
inside = (col > m) & (col < n - m) & (row > m) & (row < n - m)


def f1_for(lo, hi, asp, zreq, frac=0.25, smin=2.5, smax=6.0):
    mod.ZMIN_REQ = zreq
    mod.SMOOTH_FRAC, mod.SMOOTH_MIN_NM, mod.SMOOTH_MAX_NM = frac, smin, smax
    want = inside & (P[:, 2] >= lo) & (P[:, 2] <= hi) & (P[:, 3] >= asp[0]) & (P[:, 3] <= asp[1])
    wi = np.where(want)[0]
    found = mod._detect(d, px, lo, hi, asp, {})
    F = [f for f in found if m < f[0] < n - m and m < f[1] < n - m]
    used = set(); tp = 0
    for f in F:
        for j in wi:
            if j not in used and math.hypot((col[j] - f[0]) * px, (row[j] - f[1]) * px) <= 0.5 * P[j, 2] + 5:
                used.add(j); tp += 1; break
    pr = tp / max(len(F), 1); rc = tp / max(len(wi), 1)
    return len(wi), len(F), tp, pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)


for lo in (10, 20, 40):
    for zreq in (4.2, 5.0, 6.0, 7.0):
        for (frac, smin, smax) in ((0.25, 2.5, 6.0), (0.5, 3.0, 6.0), (0.5, 4.0, 8.0)):
            r = f1_for(lo, 3 * lo, (1.0, 1.6), zreq, frac, smin, smax)
            print("lo=%d zreq=%.1f smooth(%.2f,%.1f,%.1f): want %d found %d tp %d P %.2f R %.2f F1 %.2f" % ((lo, zreq, frac, smin, smax) + r))
