"""Measurement bias of rod w, l, D against truth for detections that sit on a true rod (any size)."""
import math
import pickle
import sys
import numpy as np

LAB = "<repo>/results/factory_runs/1218-054106_find_particles_X20/lab/find_particles/"
rows = []
for seed in [int(s) for s in sys.argv[1:]]:
    d = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    tr = [t for t in d["truth"] if t["shape"] == "rod"]
    dets = np.array(d["dets"], dtype=float)
    for q in dets:
        if q[4] < 20:
            continue
        dist = np.array([math.hypot(t["x"] - q[0], t["y"] - q[1]) for t in tr])
        k = int(np.argmin(dist))
        t = tr[k]
        if dist[k] > 0.3 * t["size"]["L"] * 0.5 + 3:     # detection centre within ~0.15 L of the true centre
            continue
        l, w = q[6], q[7]
        if l / max(w, 1) < 1.8:
            continue
        rows.append((seed, t["D"], q[2], t["size"]["d"], w, t["size"]["L"], l, q[3], q[8], q[9]))
rows = np.array(rows)
print("n", len(rows))
for lo, hi in ((0, 20), (20, 30), (30, 40), (40, 60), (60, 200)):
    s = rows[(rows[:, 1] >= lo) & (rows[:, 1] < hi)]
    if len(s) == 0:
        continue
    print("D_true %3d-%3d n=%3d  Dmeas/Dtrue median %.3f | w-d median %+.2f (q25 %+.2f q75 %+.2f) | l-L median %+.1f  l/L median %.3f (q10 %.3f q90 %.3f)" % (
        lo, hi, len(s), np.median(s[:, 2] / s[:, 1]), np.median(s[:, 4] - s[:, 3]), np.percentile(s[:, 4] - s[:, 3], 25),
        np.percentile(s[:, 4] - s[:, 3], 75), np.median(s[:, 6] - s[:, 5]), np.median(s[:, 6] / s[:, 5]),
        np.percentile(s[:, 6] / s[:, 5], 10), np.percentile(s[:, 6] / s[:, 5], 90)))
# upper envelope of l/L
for lo, hi in ((20, 40), (40, 70)):
    s = rows[(rows[:, 1] >= lo) & (rows[:, 1] < hi)]
    print("D_true", lo, hi, "l/L percentiles 50/75/90/100:", np.round(np.percentile(s[:, 6] / s[:, 5], [50, 75, 90, 100]), 3))
