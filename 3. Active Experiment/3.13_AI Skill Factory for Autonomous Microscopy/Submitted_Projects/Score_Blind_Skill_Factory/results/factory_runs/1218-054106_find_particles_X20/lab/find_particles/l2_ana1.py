"""Loop2 try1 analysis (offline, saved tiles): measured w, l, eqd vs true d, L, D for detections that sit on a true rod."""
import math
import sys

import numpy as np

from ana2 import load

rows = []
for seed in [int(s) for s in sys.argv[1:]]:
    d = load(seed)
    tr = [t for t in d["truth"] if t["shape"] in ("rod",) or "L" in t["size"]]
    dets = np.array(d["dets"], dtype=float)
    for q in dets:
        x, y, eqd, a, de, area, l, w, fill, depth = q
        best, bd = None, 1e9
        for t in tr:
            dist = math.hypot(t["x"] - x, t["y"] - y)
            if dist < bd:
                best, bd = t, dist
        if best is not None and bd < 0.4 * best["D"] + 3:
            rows.append((seed, best["size"]["d"], best["size"]["L"], best["D"], w, l, eqd, a, fill, depth, bd))
rows = np.array(rows)
print("n", len(rows))
# bias of w, l vs true d, L by true d bins
for lo, hi in [(8, 12), (12, 16), (16, 20), (20, 25), (25, 32), (32, 45), (45, 80)]:
    s = (rows[:, 1] >= lo) & (rows[:, 1] < hi) & (rows[:, 4] >= 3)
    if s.sum() < 3:
        continue
    r = rows[s]
    print("true d %2d-%2d n=%3d  w-d mean %5.2f sd %4.2f | l-L mean %6.2f sd %5.2f | measured eqd / true D median %.3f p10 %.3f p90 %.3f" % (
        lo, hi, s.sum(), (r[:, 4] - r[:, 1]).mean(), (r[:, 4] - r[:, 1]).std(), (r[:, 5] - r[:, 2]).mean(), (r[:, 5] - r[:, 2]).std(),
        np.median(r[:, 6] / r[:, 3]), np.percentile(r[:, 6] / r[:, 3], 10), np.percentile(r[:, 6] / r[:, 3], 90)))
