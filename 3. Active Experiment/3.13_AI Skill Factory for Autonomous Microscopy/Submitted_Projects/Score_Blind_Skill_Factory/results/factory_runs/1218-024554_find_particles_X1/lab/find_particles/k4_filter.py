"""k4: offline. F1 of variants of the final cut on the saved detections (seeds 344, 390), grader-identical matching."""
import pickle
import math
import numpy as np

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"


def aspect_of(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


def f1(found, ps):
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i); tp += 1
                break
    pr = tp / len(found) if found else 0.0
    rc = tp / len(ps) if ps else 1.0
    return (2 * pr * rc / (pr + rc) if pr + rc else 0.0), len(found), tp, len(ps)


for seed in (344, 390):
    r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    ox, oy = r["truth"]["offset_nm"]
    cx, cy = r["truth"]["centre_nm"]
    lo, hi = r["params"]["size_nm"]; alo, ahi = r["params"]["aspect"]
    ps = [p for p in r["particles"] if abs(p["x_nm"] - cx - ox) <= 3000 and abs(p["y_nm"] - cy - oy) <= 3000
          and lo <= p["equivalent_diameter_nm"] <= hi and alo <= aspect_of(p) <= ahi]
    det = np.array(r["out"]["detections"])
    # det: x,y,eqd,asp,de,eq_lo,eq_hi,a_lo,a_hi (stage nm; skill frame -> add offset for grader)
    pos = lambda m: [(d[0] + ox, d[1] + oy) for d in det[m]]
    base = (det[:, 6] >= lo) & (det[:, 5] <= hi) & (det[:, 8] >= alo) & (det[:, 7] <= ahi) & (abs(det[:, 0] - 0) < 1e9)
    print("seed", seed, "true", len(ps), "base", f1(pos(base), ps))
    pt = (det[:, 2] >= lo) & (det[:, 2] <= hi)
    print("  point-estimate window (no tol):", f1(pos(pt & (det[:, 3] <= ahi)), ps))
    print("  base & asp==1 (compact only):", f1(pos(base & (det[:, 3] <= 1.0001)), ps))
    for tol in (1.0, 2.0, 3.0):
        # tolerance +-tol nm on eqd point estimate
        m = (det[:, 2] + tol >= lo) & (det[:, 2] - tol <= hi) & (det[:, 3] <= 1.0001)
        print("  compact only, eqd within +-%.0f nm of window:" % tol, f1(pos(m), ps))
    for sh in (-4, -2, 2, 4):
        m = (det[:, 2] + sh >= lo) & (det[:, 2] + sh <= hi) & (det[:, 3] <= 1.0001)
        print("  compact only, eqd shifted %+d:" % sh, f1(pos(m), ps))
    # border distance
    for de in (10, 20, 30):
        m = base & (det[:, 3] <= 1.0001) & (det[:, 4] >= de)
        print("  compact only, border >=%d:" % de, f1(pos(m), ps))
