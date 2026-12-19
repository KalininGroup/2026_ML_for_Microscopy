"""offline test of a tilt-corrected rescue rule on saved detections (exp1_<seed>.pkl)."""
import pickle, sys, math
import numpy as np
LAB = "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles/"


def score(pk, pos):
    lo, hi = pk["params"]["size_nm"]; alo, ahi = pk["params"]["aspect"]
    ps = [p for p in pk["particles"] if lo <= p["D"] <= hi and alo <= p["a"] <= ahi]
    used, tp = set(), 0
    for x, y in pos:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(pos) if pos else 0
    rec = tp / len(ps)
    return tp, len(pos), len(ps), (2 * prec * rec / (prec + rec) if prec + rec else 0)


def run(seed, q=25, cmin=0.35, amin=1.4, verbose=False, use_rescue=True):
    pk = pickle.load(open(LAB + "exp1_%d.pkl" % seed, "rb"))
    lo, hi = pk["params"]["size_nm"]; alo, ahi = pk["params"]["aspect"]
    det = np.array(pk["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth
    pxn = pk["px"] * 1e9
    flat = (det[:, 3] >= 3.5) & (det[:, 8] >= 0.6) & (det[:, 7] >= 3 * pxn) & (det[:, 2] >= 0.6 * lo)
    kr = np.percentile(np.abs(det[flat, 9]) / det[flat, 7], q) if flat.sum() > 5 else None
    pos = []
    n_resc = 0
    for r in det:
        x, y, D, a, de, area, l, w, fill, dep = r
        ok = lo <= D <= hi and alo / 1.2 <= a <= ahi * 1.2
        if not ok and use_rescue and kr is not None and amin <= a < alo / 1.2 + 0.0 and fill >= 0.55 and w >= 3 * pxn:
            c = min(1.0, kr * w / abs(dep))
            if c >= cmin and c < 0.85:
                s = math.sqrt(1 - c * c)
                lt = (l - w * s) / c
                if lt > l:
                    Dt = (1.5 * w * w * lt) ** (1 / 3); at = lt / w
                    if lo <= Dt <= hi and alo / 1.2 <= at <= ahi * 1.2:
                        ok = True; n_resc += 1
        if ok:
            pos.append((x, y))
    return score(pk, pos), n_resc, kr


if __name__ == "__main__":
    for seed in (278, 482):
        print(seed, "base", run(seed, use_rescue=False)[0])
