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
for k, s_nm in ((3.0, 3.0), (3.0, 5.0), (3.5, 5.0)):
    det.blobs.__defaults__ = (k, s_nm)
    found = det.detect(d, px, 0, 1e9, (1.0, 1.6), k=k, half=False, return_all=True)
    F = np.array([[f[0], f[1], f[2]] for f in found])
    F = F[(F[:, 0] > m) & (F[:, 0] < n - m) & (F[:, 1] > m) & (F[:, 1] < n - m)]
    for a in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        sel = F[(F[:, 2] >= a * lo) & (F[:, 2] <= 1.0 * hi)]
        used = set(); tp = 0
        for f in sel:
            for j in wi:
                if j not in used and math.hypot((col[j] - f[0]) * px, (row[j] - f[1]) * px) <= 0.5 * P[j, 2] + 5:
                    used.add(j); tp += 1; break
        pr = tp / max(len(sel), 1); rc = tp / len(wi)
        print("k=%.1f s=%.1f a=%.1f found %d tp %d P %.2f R %.2f F1 %.2f" % (k, s_nm, a, len(sel), tp, pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)))
