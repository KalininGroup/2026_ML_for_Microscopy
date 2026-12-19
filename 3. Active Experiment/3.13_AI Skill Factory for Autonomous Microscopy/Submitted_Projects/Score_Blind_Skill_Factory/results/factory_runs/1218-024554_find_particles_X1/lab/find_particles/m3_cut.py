"""m3: offline F1 of cut variants on the saved candidate lists (seeds 344, 390)."""
import math
import pickle

import numpy as np

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"


def aspect_of(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


def f1(found, ps):
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p[0] - x, p[1] - y) <= 0.5 * p[2] + 5:
                used.add(i); tp += 1
                break
    pr = tp / len(found) if found else 0.0
    rc = tp / len(ps) if ps else 1.0
    return (2 * pr * rc / (pr + rc) if pr + rc else 0.0), len(found), tp, len(ps)


D = {}
for seed in (344, 390):
    r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    ox, oy = r["truth"]["offset_nm"]; cx, cy = r["truth"]["centre_nm"]
    lo, hi = r["params"]["size_nm"]; alo, ahi = r["params"]["aspect"]
    ps = []
    for p in r["particles"]:
        x, y = p["x_nm"] - ox, p["y_nm"] - oy
        if abs(x - cx - ox) <= 3000 and abs(y - cy - oy) <= 3000 and lo <= p["equivalent_diameter_nm"] <= hi and alo <= aspect_of(p) <= ahi:
            ps.append((x, y, float(p["equivalent_diameter_nm"])))
    D[seed] = (np.array(r["out"]["detections"]), ps, lo, hi, alo, ahi)


def run(name, fn):
    out = []
    for seed, (det, ps, lo, hi, alo, ahi) in D.items():
        found = [(d[0], d[1]) for d in det if fn(d, lo, hi, alo, ahi)]
        out.append(f1(found, ps))
    print("%-44s" % name, " | ".join("F1 %.3f f%d m%d/%d" % o for o in out), " mean %.3f" % np.mean([o[0] for o in out]))


# columns: x, y, eqd, asp, de, eq_lo, eq_hi, a_lo, a_hi
run("baseline (as skill)", lambda d, lo, hi, alo, ahi: not (d[6] < lo or d[5] > hi) and not (d[8] < alo or d[7] > ahi))
run("no tolerance (point estimate)", lambda d, lo, hi, alo, ahi: lo <= d[2] <= hi and alo <= d[3] <= ahi)
for s in (-3, 0, 2, 4, 6, 8):
    run("eqd in [lo+%d, hi], asp point" % s, lambda d, lo, hi, alo, ahi, s=s: lo + s <= d[2] <= hi and alo <= d[3] <= ahi)
for s in (2, 4, 6):
    run("eqd in [lo+%d, hi], asp<=1.3" % s, lambda d, lo, hi, alo, ahi, s=s: lo + s <= d[2] <= hi and d[3] <= 1.3)
run("tolerance-edge asp (a_lo<=ahi) only eqd pt", lambda d, lo, hi, alo, ahi: lo <= d[2] <= hi and not (d[8] < alo or d[7] > ahi))
# size distribution of candidates in [lo-10, hi+10]
for seed, (det, ps, lo, hi, alo, ahi) in D.items():
    sel = det[(det[:, 3] <= 1.6)]
    print(seed, "candidates asp<=1.6 by measured D (bins 10 from 20):", np.histogram(sel[:, 2], bins=np.arange(20, 140, 10))[0], " wanted true:", len(ps))
