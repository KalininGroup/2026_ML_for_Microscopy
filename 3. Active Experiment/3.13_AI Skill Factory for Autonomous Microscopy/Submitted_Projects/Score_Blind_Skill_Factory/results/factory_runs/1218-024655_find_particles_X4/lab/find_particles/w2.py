"""Offline: estimated eqd (additive measured halo) vs the true eqd of the nearest true particle, per seed."""
import math
import pickle
import sys

import numpy as np

sys.path.insert(0, "external/repo")
from mlm3 import skills as S

R = "results/factory_runs/1218-024655_find_particles_X4/"
dump = pickle.load(open(R + "lab/find_particles/w1.pkl", "rb"))
for seed, d in dump.items():
    tr = d["truth"]
    ox, oy = tr.get("offset_nm", (0.0, 0.0))
    cx, cy = tr["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = S._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    P = np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], S._aspect(p)] for p in ps])
    dets = np.array(d["dets"])          # x, y, eqd, a, de, dA, L, W, dark
    rows = []
    for t in dets:
        x, y = t[0] + ox, t[1] + oy
        dd = np.hypot(P[:, 0] - x, P[:, 1] - y)
        j = int(np.argmin(dd))
        if dd[j] <= 0.5 * P[j, 2] + 5:
            rows.append((t[2], t[3], P[j, 2], P[j, 3], t[5], t[6], t[7], t[8]))
    rows = np.array(rows)
    print("seed", seed, d["params"], "true in box", len(P), "dets", len(dets), "matched-any-class", len(rows))
    comp = rows[rows[:, 1] == 1.0]
    rod = rows[rows[:, 1] > 1.0]
    for name, r in (("compact", comp), ("rod", rod)):
        if len(r) < 5:
            continue
        ratio = r[:, 0] / r[:, 2]
        print("  %s n=%d est/true median %.3f  p25 %.3f p75 %.3f  (est-true) median %.1f nm" % (
            name, len(r), np.median(ratio), np.percentile(ratio, 25), np.percentile(ratio, 75),
            np.median(r[:, 0] - r[:, 2])))
        for lo, hi in ((0, 20), (20, 40), (40, 80), (80, 1e9)):
            s = (r[:, 2] >= lo) & (r[:, 2] < hi)
            if s.sum() >= 4:
                print("     true D %3d-%s: n=%3d est/true median %.2f   est-true %.1f nm" % (
                    lo, ("%d" % hi if hi < 1e8 else "inf"), s.sum(), np.median(r[s, 0] / r[s, 2]), np.median(r[s, 0] - r[s, 2])))
    if len(rod):
        print("  rod aspect est/true median %.2f" % np.median(rod[:, 1] / rod[:, 3]))
    # what fraction of the true particles of the wanted class have any detection within tolerance
    w = [(p) for p in P if d["params"]["size_nm"][0] <= p[2] <= d["params"]["size_nm"][1]
         and d["params"]["aspect"][0] <= p[3] <= d["params"]["aspect"][1]]
    det_xy = dets[:, :2] + np.array([ox, oy])
    hit = 0
    for p in w:
        if (np.hypot(det_xy[:, 0] - p[0], det_xy[:, 1] - p[1]) <= 0.5 * p[2] + 5).any():
            hit += 1
    print("  wanted true %d, with ANY detection within tolerance %d (%.2f)" % (len(w), hit, hit / max(len(w), 1)))
