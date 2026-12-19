import json, math, sys, importlib.util
import numpy as np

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
lo, hi, asp = 20.0, 60.0, (1.0, 1.6)
m = 30
inside = (col > m) & (col < n - m) & (row > m) & (row < n - m)
want = inside & (P[:, 2] >= lo) & (P[:, 2] <= hi) & (P[:, 3] >= asp[0]) & (P[:, 3] <= asp[1])
print("wanted in tile interior", want.sum(), "all in interior", inside.sum())
for k in (2.8, 3.2, 3.8, 4.5):
    for half in (False, True):
        found = det.detect(d, px, lo, hi, asp, k=k, half=half)
        F = np.array([[f[0], f[1], f[2]] for f in found])
        F = F[(F[:, 0] > m) & (F[:, 0] < n - m) & (F[:, 1] > m) & (F[:, 1] < n - m)] if len(F) else F
        used = set()
        tp = 0
        wi = np.where(want)[0]
        for f in F:
            best = None
            for j in wi:
                if j in used:
                    continue
                dist = math.hypot((col[j] - f[0]) * px, (row[j] - f[1]) * px)
                if dist <= 0.5 * P[j, 2] + 5:
                    best = j
                    break
            if best is not None:
                used.add(best)
                tp += 1
        pr = tp / max(len(F), 1)
        rc = tp / max(want.sum(), 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-9)
        print("k=%.1f half=%s found %d tp %d P %.2f R %.2f F1 %.2f" % (k, half, len(F), tp, pr, rc, f1))
