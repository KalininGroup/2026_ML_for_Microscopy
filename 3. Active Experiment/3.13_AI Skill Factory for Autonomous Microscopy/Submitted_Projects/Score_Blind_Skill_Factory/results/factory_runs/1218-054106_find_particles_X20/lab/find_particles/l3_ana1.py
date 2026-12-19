"""Offline: for each wanted true particle, nearest detection (all detections, debug list) and why it was not returned;
for each returned position, nearest true particle (any class)."""
import math
import pickle
import sys

import numpy as np

LAB = "<repo>/results/factory_runs/1218-054106_find_particles_X20/lab/find_particles/"
tag = sys.argv[1]
for seed in [int(s) for s in sys.argv[2:]]:
    d = pickle.load(open(LAB + "%s_seed%d.pkl" % (tag, seed), "rb"))
    lo, hi = d["params"]["size_nm"]
    alo, ahi = d["params"]["aspect"]
    tr = d["truth"]
    want = [t for t in tr if lo <= t["D"] <= hi and alo <= t["a"] <= ahi]
    dets = np.array(d["dets"], dtype=float)           # x, y, eqd, a, de, area, l, w, fill, depth (x,y in nm frame of skill)
    pos = np.array(d["pos"])
    print("=== seed", seed, d["params"], d["check"], "true wanted", len(want))
    # which wanted are matched (greedy like grader)
    used = set(); matched_t = set()
    for (x, y) in pos:
        for i, t in enumerate(want):
            if i not in used and math.hypot(t["x"] - x, t["y"] - y) <= 0.5 * t["D"] + 5:
                used.add(i); break
    print("MISSED wanted: (x, y, trueD, true a, [true d, L]) -> nearest detection (dist, eqd, a, l, w, fill, de)")
    for i, t in enumerate(want):
        if i in used:
            continue
        dd = np.hypot(dets[:, 0] - t["x"], dets[:, 1] - t["y"])
        k = np.argsort(dd)[:2]
        s = ", ".join("[dist %.0f eqd %.0f a %.1f l %.0f w %.0f fill %.2f de %.0f]" % (dd[j], dets[j, 2], dets[j, 3], dets[j, 6], dets[j, 7], dets[j, 8], dets[j, 4]) for j in k)
        print("  (%.0f,%.0f) D %.0f a %.1f d %.0f L %.0f -> %s" % (t["x"], t["y"], t["D"], t["a"], t["size"].get("d", 0), t["size"].get("L", 0), s))
    print("FALSE returned positions: nearest true any class")
    ok = set()
    used2 = set()
    for (x, y) in pos:
        hit = False
        for i, t in enumerate(want):
            if i not in used2 and math.hypot(t["x"] - x, t["y"] - y) <= 0.5 * t["D"] + 5:
                used2.add(i); hit = True; break
        if hit:
            continue
        dd = np.array([math.hypot(t["x"] - x, t["y"] - y) for t in tr])
        j = int(np.argmin(dd)); t = tr[j]
        # detection data for this position
        dk = np.hypot(dets[:, 0] - x, dets[:, 1] - y)
        q = int(np.argmin(dk))
        print("  (%.0f,%.0f) meas eqd %.0f a %.1f l %.0f w %.0f | nearest true dist %.0f D %.0f a %.1f d %.0f L %.0f %s%s" % (
            x, y, dets[q, 2], dets[q, 3], dets[q, 6], dets[q, 7], dd[j], t["D"], t["a"], t["size"].get("d", 0), t["size"].get("L", 0), t["shape"],
            " (WANTED but already used/not within tol)" if (lo <= t["D"] <= hi and alo <= t["a"] <= ahi) else ""))
