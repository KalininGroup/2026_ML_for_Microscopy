"""m2: size / population of the returned FPs and of the rejected wanted ones (seeds 344, 390)."""
import pickle
from collections import Counter

import numpy as np

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"


def aspect_of(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


for seed in (344, 390):
    r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    ox, oy = r["truth"]["offset_nm"]; cx, cy = r["truth"]["centre_nm"]
    lo, hi = r["params"]["size_nm"]; alo, ahi = r["params"]["aspect"]
    P = r["particles"]
    tx = np.array([p["x_nm"] - ox for p in P]); ty = np.array([p["y_nm"] - oy for p in P])
    td = np.array([float(p["equivalent_diameter_nm"]) for p in P])
    ta = np.array([aspect_of(p) for p in P])
    pop = np.array([p["population"] for p in P])
    inbox = (abs(tx - cx - ox) <= 3000) & (abs(ty - cy - oy) <= 3000)
    wanted = inbox & (td >= lo) & (td <= hi) & (ta >= alo) & (ta <= ahi)
    tol = 0.5 * td + 5
    det = np.array(r["out"]["detections"])
    pos = np.array(r["out"]["positions_nm"])
    print("=== seed", seed)
    # density of true particles per size bin (MgO cubes only)
    mg = inbox & (pop == "MgO cube")
    print(" MgO cube true D histogram (bins of 10 nm from 20):", np.histogram(td[mg], bins=np.arange(20, 140, 10))[0])
    print(" Au/ZnO D hist:", np.histogram(td[inbox & (pop != "MgO cube")], bins=np.arange(0, 140, 10))[0])
    # returned FPs: true pop / size / measured size
    rows = []
    for p in pos:
        d = np.hypot(tx - p[0], ty - p[1])
        k = int(d.argmin())
        if d[k] <= tol[k] and not wanted[k]:
            # find detection nearest to p
            dd = np.hypot(det[:, 0] - p[0], det[:, 1] - p[1]); q = int(dd.argmin())
            rows.append((pop[k], td[k], ta[k], det[q, 2], det[q, 3]))
    c = Counter(r_[0] for r_ in rows)
    print(" FP on particles by population:", dict(c))
    for pp in c:
        v = np.array([(a[1], a[2], a[3], a[4]) for a in rows if a[0] == pp])
        print("   %-9s true D pct 10/50/90 %s ; true asp med %.2f ; meas D med %.1f ; meas asp med %.2f" % (
            pp, np.round(np.percentile(v[:, 0], [10, 50, 90]), 0), np.median(v[:, 1]), np.median(v[:, 2]), np.median(v[:, 3])))
    # wanted that have a candidate but were rejected: measured vs true
    dist = np.hypot(det[:, 0][None, :] - tx[:, None], det[:, 1][None, :] - ty[:, None])
    j = dist.argmin(1); has = (dist.min(1) <= tol)
    rej = []
    for i in np.nonzero(wanted & has)[0]:
        d = det[j[i]]
        ok = not (d[6] < lo or d[5] > hi) and not (d[8] < alo or d[7] > ahi)
        if not ok:
            rej.append((td[i], d[2], d[3], d[7], d[8]))
    rej = np.array(rej)
    print(" rejected wanted (n=%d): true D pct 10/50/90 %s, meas D pct 10/50/90 %s, meas asp pct 10/50/90 %s" % (
        len(rej), np.round(np.percentile(rej[:, 0], [10, 50, 90]), 0), np.round(np.percentile(rej[:, 1], [10, 50, 90]), 0),
        np.round(np.percentile(rej[:, 2], [10, 50, 90]), 2)))
    print("   of which meas D < true-12: %d ; meas D > true+12: %d ; |err|<=12 (aspect-driven?): %d" % (
        (rej[:, 1] < rej[:, 0] - 12).sum(), (rej[:, 1] > rej[:, 0] + 12).sum(), (abs(rej[:, 1] - rej[:, 0]) <= 12).sum()))
    # wanted with no candidate: true size distribution
    miss = wanted & ~has
    print(" wanted w/o candidate (n=%d): true D pct 10/50/90 %s" % (miss.sum(), np.round(np.percentile(td[miss], [10, 50, 90]), 0)))
    print(" wanted with candidate true D pct 10/50/90 %s" % np.round(np.percentile(td[wanted & has], [10, 50, 90]), 0))
