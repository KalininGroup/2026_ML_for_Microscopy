"""Where are the misses and false positives of the try0 skill on thin seeds (ground truth for diagnosis only)."""
import math
import sys
import numpy as np
from ana2 import load, f1_of

for seed in [int(s) for s in sys.argv[1:]]:
    d = load(seed)
    lo, hi = d["params"]["size_nm"]
    alo, ahi = d["params"]["aspect"]
    tr = d["truth"]
    dets = np.array(d["dets"], dtype=float)
    x0, y0 = [v * 1e9 for v in d["x0y0"]]
    want = [t for t in tr if lo <= t["D"] <= hi and alo <= t["a"] <= ahi]
    ret = [q for q in dets if lo <= q[2] <= hi and alo / 1.2 <= q[3] <= ahi * 1.2 and abs(q[0] - x0) < 3000 and abs(q[1] - y0) < 3000]
    print("== seed", seed, d["params"], "true", len(want), "ret", len(ret), f1_of([(q[0], q[1]) for q in ret], want), "pxn", d["px"] * 1e9)
    print(" truth x range", min(t["x"] for t in tr), max(t["x"] for t in tr), "x0,y0", x0, y0)
    # misses: wanted not matched by any returned detection
    used = set()
    for q in ret:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p["x"] - q[0], p["y"] - q[1]) <= 0.5 * p["D"] + 5:
                used.add(i)
                break
    print(" MISSES (wanted, unmatched): nearest detection of any kind")
    for i, p in enumerate(want):
        if i in used:
            continue
        dist = np.hypot(dets[:, 0] - p["x"], dets[:, 1] - p["y"])
        k = int(np.argmin(dist))
        q = dets[k]
        inbox = abs(p["x"] - x0) < 3000 and abs(p["y"] - y0) < 3000
        print("  M true D=%5.1f a=%5.1f L=%s d=%s pos(%6.0f,%6.0f) rel(%5.0f,%5.0f) | nearest det dist %5.0f eqd=%5.1f a=%4.2f l=%5.0f w=%5.1f fill=%.2f de=%3.0f %s" % (
            p["D"], p["a"], round(p["size"].get("L", 0)), round(p["size"].get("d", 0), 1), p["x"], p["y"], p["x"] - x0, p["y"] - y0,
            dist[k], q[2], q[3], q[6], q[7], q[8], q[4], "" if inbox else "OUT"))
    print(" FALSE POSITIVES")
    used = set()
    for q in ret:
        hit = None
        for i, p in enumerate(want):
            if i not in used and math.hypot(p["x"] - q[0], p["y"] - q[1]) <= 0.5 * p["D"] + 5:
                hit = i; used.add(i); break
        if hit is not None:
            continue
        dist = np.array([math.hypot(t["x"] - q[0], t["y"] - q[1]) for t in tr])
        k = int(np.argmin(dist)); t = tr[k]
        print("  F det eqd=%5.1f a=%4.2f l=%5.0f w=%5.1f fill=%.2f | nearest truth %s D=%5.1f a=%5.1f L=%s d=%s dist %4.0f" % (
            q[2], q[3], q[6], q[7], q[8], t["shape"], t["D"], t["a"], round(t["size"].get("L", 0)), round(t["size"].get("d", 0), 1), dist[k]))
