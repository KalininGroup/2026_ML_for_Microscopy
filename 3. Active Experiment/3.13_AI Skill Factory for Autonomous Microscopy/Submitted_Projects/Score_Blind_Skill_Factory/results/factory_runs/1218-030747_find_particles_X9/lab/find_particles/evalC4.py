import json, math, sys
import numpy as np
import warnings
warnings.filterwarnings("ignore")
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
sys.path.insert(0, LAB)
import det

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
lo, hi = 20.0, 60.0
want = inside & (P[:, 2] >= lo) & (P[:, 2] <= hi) & (P[:, 3] <= 1.6)
wi = np.where(want)[0]
det.blobs.__defaults__ = (3.0, 5.0)
for half in (False, True):
    found = det.detect(d, px, 0, 1e9, (1.0, 1.6), k=3.0, half=half, return_all=True)
    F = np.array([[f[0], f[1], f[2], f[4]] for f in found])
    F = F[(F[:, 0] > m) & (F[:, 0] < n - m) & (F[:, 1] > m) & (F[:, 1] < n - m)]
    # est/true vs zmin for matched (any truth particle)
    allp = np.where(inside)[0]
    rows = []
    for f in F:
        dist = np.hypot((col[allp] - f[0]) * px, (row[allp] - f[1]) * px)
        j = int(np.argmin(dist))
        if dist[j] <= 0.5 * P[allp[j], 2] + 5:
            rows.append((f[3], f[2], P[allp[j], 2]))
    rows = np.array(rows)
    for a, b in ((-4, -3), (-6, -4), (-9, -6), (-14, -9), (-100, -14)):
        s = (rows[:, 0] >= a) & (rows[:, 0] < b) & (rows[:, 2] > 12)
        if s.sum() > 2:
            print("half", half, "zmin in [%d,%d): n=%d est/true median %.2f" % (a, b, s.sum(), np.median(rows[s, 1] / rows[s, 2])))
    rules = {
        "flat0.7": lambda z: 0.7,
        "flat0.85": lambda z: 0.85,
        "z-dep A": lambda z: 1.0 if z < -12 else 0.85 if z < -8 else 0.7 if z < -5 else 0.55,
        "z-dep B": lambda z: 0.95 if z < -12 else 0.8 if z < -8 else 0.65 if z < -5 else 0.5,
        "z-dep C": lambda z: 1.0 if z < -10 else 0.75 if z < -6 else 0.55,
    }
    for name, fn in rules.items():
        sel = np.array([f for f in F if f[2] >= lo * fn(f[3]) and f[2] <= hi])
        used = set(); tp = 0
        for f in sel:
            for j in wi:
                if j not in used and math.hypot((col[j] - f[0]) * px, (row[j] - f[1]) * px) <= 0.5 * P[j, 2] + 5:
                    used.add(j); tp += 1; break
        pr = tp / max(len(sel), 1); rc = tp / len(wi)
        print("half=%s %-9s found %3d tp %3d P %.2f R %.2f F1 %.2f" % (half, name, len(sel), tp, pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)))
