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
for k, half in ((3.0, False), (3.0, True)):
    found = det.detect(d, px, 0, 1e9, (1.0, 1.6), k=k, half=half, return_all=True)
    F = np.array([[f[0], f[1], f[2], f[4]] for f in found])
    print("k", k, "half", half, "n detections (any size, aspect<2):", len(F))
    rat = []
    det_flag = []
    for j in np.where(want)[0]:
        dist = np.hypot((F[:, 0] - col[j]) * px, (F[:, 1] - row[j]) * px)
        i = int(np.argmin(dist))
        if dist[i] <= 0.5 * P[j, 2] + 5:
            rat.append((P[j, 2], F[i, 2], F[i, 3]))
            det_flag.append(1)
        else:
            det_flag.append(0)
    rat = np.array(rat)
    print(" detected any-size:", len(rat), "of", want.sum())
    for a, b in ((20, 30), (30, 40), (40, 60)):
        s = (rat[:, 0] >= a) & (rat[:, 0] < b)
        print("  true deq %d-%d: n=%d  est/true median %.2f  p10 %.2f p90 %.2f" % (a, b, s.sum(), np.median(rat[s, 1] / rat[s, 0]), np.percentile(rat[s, 1] / rat[s, 0], 10), np.percentile(rat[s, 1] / rat[s, 0], 90)))
    # what are the undetected like?
    dflag = np.array(det_flag)
    idx = np.where(want)[0]
    print(" undetected true deq median", np.median(P[idx[dflag == 0], 2]) if (dflag == 0).any() else None)
