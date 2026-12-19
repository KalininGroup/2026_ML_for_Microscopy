import math
import pickle
import sys

import numpy as np

LAB = "<repo>/results/factory_runs/1218-051538_find_particles_X18/lab/find_particles/"
for seed in [int(s) for s in sys.argv[1:]]:
    d = pickle.load(open(LAB + "seed%d.pkl" % seed, "rb"))
    prm = d["params"]
    lo, hi = prm["size_nm"]
    alo, ahi = prm["aspect"]
    tp = d["truth"]
    want = [p for p in tp if lo <= p["D"] <= hi and alo <= p["a"] <= ahi]
    dets = np.array(d["res"]["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth
    pos = np.array(d["res"]["positions_nm"])
    print("SEED", seed, prm, d["check"])
    # wanted: classify
    cnt = {"hit": 0, "missed_not_detected": 0, "detected_wrong_size": 0, "out_of_window_aspect": 0}
    rows = []
    for p in want:
        dd = np.hypot(dets[:, 0] - p["x"], dets[:, 1] - p["y"])
        tol = 0.5 * p["D"] + 5
        close = np.nonzero(dd <= tol)[0]
        inret = len(pos) and np.min(np.hypot(pos[:, 0] - p["x"], pos[:, 1] - p["y"])) <= tol
        if len(close) == 0:
            rows.append(("NODET", p, None))
            continue
        j = close[np.argmin(dd[close])]
        rows.append(("RET " if inret else "CUT ", p, dets[j]))
    for tag, p, dj in sorted(rows, key=lambda r: r[0]):
        if dj is None:
            print(tag, "true D %.0f a %.1f L %.0f d %.0f %s" % (p["D"], p["a"], p["size"].get("L", 0), p["size"].get("d", 0), p["shape"]))
        else:
            print(tag, "true D %.0f a %.1f L %.0f d %.0f | meas D %.0f a %.1f l %.0f w %.0f fill %.2f de %.0f depth %.1f" % (
                p["D"], p["a"], p["size"].get("L", 0), p["size"].get("d", 0), dj[2], dj[3], dj[6], dj[7], dj[8], dj[4], dj[9]))
    # false positives
    print("--- FP")
    used = set()
    for q in pos:
        hit = False
        for i, p in enumerate(want):
            if i in used:
                continue
            if math.hypot(p["x"] - q[0], p["y"] - q[1]) <= 0.5 * p["D"] + 5:
                used.add(i); hit = True
                break
        if hit:
            continue
        dd = np.array([math.hypot(p["x"] - q[0], p["y"] - q[1]) for p in tp])
        i = int(np.argmin(dd)); p = tp[i]
        jj = int(np.argmin(np.hypot(dets[:, 0] - q[0], dets[:, 1] - q[1])))
        print("FP (%.0f,%.0f): nearest true D %.0f a %.1f %s dist %.0f | meas D %.0f a %.1f l %.0f w %.0f fill %.2f" % (
            q[0], q[1], p["D"], p["a"], p["shape"], dd[i], dets[jj, 2], dets[jj, 3], dets[jj, 6], dets[jj, 7], dets[jj, 8]))
