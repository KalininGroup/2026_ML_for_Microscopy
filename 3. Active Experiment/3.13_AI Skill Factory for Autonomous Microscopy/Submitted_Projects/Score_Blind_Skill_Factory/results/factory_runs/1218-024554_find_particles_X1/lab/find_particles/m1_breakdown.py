"""m1: where do P and R go for the 40-120 nm compact window (saved exp1 pickles)."""
import math
import pickle
import sys
from collections import Counter, defaultdict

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
    det = np.array(r["out"]["detections"])    # x, y, eqd, asp, de, eq_lo, eq_hi, a_lo, a_hi
    pos = np.array(r["out"]["positions_nm"])
    print("=== seed", seed, "wanted", wanted.sum(), "candidates", len(det), "returned", len(pos))
    print(" populations in box:", Counter(pop[inbox]).most_common())
    print(" wanted by population:", Counter(pop[wanted]).most_common())
    # recall ceiling: wanted particle with any candidate within tolerance
    tol = 0.5 * td + 5
    dist = np.hypot(det[:, 0][None, :] - tx[:, None], det[:, 1][None, :] - ty[:, None])
    near = dist <= tol[:, None]
    has = near.any(1)
    print(" wanted having a candidate within tol: %d / %d" % ((has & wanted).sum(), wanted.sum()))
    for pp in sorted(set(pop[wanted])):
        m_ = wanted & (pop == pp)
        print("   %-12s wanted %3d  with-candidate %3d" % (pp, m_.sum(), (has & m_).sum()))
    # for wanted with a candidate: measured eqd error (nearest candidate)
    j = dist.argmin(1)
    err = det[j, 2] - td
    mm = wanted & has
    print(" measured - true eqd on wanted+candidate: pct5/25/50/75/95", np.round(np.percentile(err[mm], [5, 25, 50, 75, 95]), 1))
    for pp in sorted(set(pop[wanted])):
        m_ = mm & (pop == pp)
        if m_.sum() > 5:
            print("   %-12s n=%d err pct 5/25/50/75/95 %s ; meas asp median %.2f" % (pp, m_.sum(), np.round(np.percentile(err[m_], [5, 25, 50, 75, 95]), 1), np.median(det[j[m_], 3])))
    # which wanted are rejected by the cut though candidate exists? eq_hi<lo or eq_lo>hi or aspect fail
    cutfail = []
    for i in np.nonzero(mm)[0]:
        d = det[j[i]]
        ok = not (d[6] < lo or d[5] > hi) and not (d[8] < alo or d[7] > ahi)
        cutfail.append(not ok)
    cutfail = np.array(cutfail)
    idx = np.nonzero(mm)[0]
    print(" of wanted+candidate, rejected by cut: %d / %d ; by size %d, by aspect %d" % (
        cutfail.sum(), len(idx),
        sum(1 for i, f in zip(idx, cutfail) if f and (det[j[i]][6] < lo or det[j[i]][5] > hi)),
        sum(1 for i, f in zip(idx, cutfail) if f and (det[j[i]][8] < alo or det[j[i]][7] > ahi))))
    # returned positions: matched / what are the unmatched
    cnt = Counter()
    for p in pos:
        d = np.hypot(tx - p[0], ty - p[1])
        k = int(d.argmin())
        ok = d[k] <= tol[k] and wanted[k]
        if ok:
            cnt["match"] += 1
        elif d[k] <= tol[k]:
            cnt["on particle not wanted (size %s asp %s)" % ("in" if lo <= td[k] <= hi else ("small" if td[k] < lo else "big"), "in" if alo <= ta[k] <= ahi else "out")] += 1
        else:
            cnt["no particle under"] += 1
    print(" returned:", dict(cnt))
