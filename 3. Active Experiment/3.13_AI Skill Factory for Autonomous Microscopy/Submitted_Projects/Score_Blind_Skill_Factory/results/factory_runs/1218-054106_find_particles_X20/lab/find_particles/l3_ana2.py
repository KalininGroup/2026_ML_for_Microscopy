"""Offline: scatter of measured D estimators against true D for detections sitting on true rods; then F1 of the
accept rule with variants of the D estimator on saved detections (ground truth only to score)."""
import math
import pickle
import sys

import numpy as np

LAB = "<repo>/results/factory_runs/1218-054106_find_particles_X20/lab/find_particles/"
ROD_EL, ROD_FILL, FORE = 1.8, 0.55, math.sqrt(3) / 2


def load(name):
    return pickle.load(open(LAB + name, "rb"))


def f1_of(pos, want):
    used, tp = set(), 0
    for (x, y) in pos:
        for i, t in enumerate(want):
            if i not in used and math.hypot(t["x"] - x, t["y"] - y) <= 0.5 * t["D"] + 5:
                used.add(i); tp += 1; break
    f = len(pos); n = len(want)
    p = tp / f if f else 0; r = tp / n if n else 1
    return (2 * p * r / (p + r) if p + r else 0), tp, f, n


def apod(dets, hi, pxn):
    # A_pop as in the skill: p80 of l/w over resolved rods (w >= 5 px, de >= 25 px*pxn)
    pop = [l / w for (x, y, e, a, de, ar, l, w, fl, dp) in dets
           if l / w >= ROD_EL and fl >= ROD_FILL and w / pxn >= 5 and de >= 25 and l <= max(300, 3 * hi)]
    if len(pop) >= 10:
        p80, p90 = np.percentile(pop, [80, 90])
        if p90 <= 1.25 * p80:
            return float(p80)
    return None


def classify(variant, ar, l, w, fill, pxn, a_pop):
    a = l / max(w, 1e-6); npx = w / pxn
    if a >= ROD_EL and fill >= ROD_FILL and npx >= 2.0:
        if variant == "cur":
            if a_pop is not None and npx >= 5:
                lc = max(l, a_pop * w)
                return (1.5 * w * w * lc) ** (1 / 3), lc / w
            lc = l / FORE
            return (1.5 * w * w * lc) ** (1 / 3), lc / w
        if variant == "len":      # D from the projected length and the population aspect: D = (1.5 l^3 / A^2)^(1/3)
            if a_pop is not None and npx >= 5:
                return (1.5 * l ** 3 / a_pop ** 2) ** (1 / 3), a_pop
            lc = l / FORE
            return (1.5 * w * w * lc) ** (1 / 3), lc / w
        if variant == "geo":      # geometric mean of width based and length based D
            if a_pop is not None and npx >= 5:
                dw = (1.5 * w * w * a_pop * w) ** (1 / 3)
                dl = (1.5 * l ** 3 / a_pop ** 2) ** (1 / 3)
                return math.sqrt(dw * dl), a_pop
            lc = l / FORE
            return (1.5 * w * w * lc) ** (1 / 3), lc / w
        if variant == "free":     # (1.5 w^2 l)^(1/3) with the measured l (no aspect prior), l not foreshortened
            return (1.5 * w * w * l) ** (1 / 3), a
    if fill >= 0.9 and npx >= 6.0:
        return 1.2407 * math.sqrt(ar), a
    return math.sqrt(4.0 * ar / math.pi), a


if __name__ == "__main__":
    files = sys.argv[1:]
    for fn in files:
        d = load(fn)
        lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
        if ahi < 2:
            continue
        pxn = d["px"] * 1e9
        dets = d["dets"]
        a_pop = apod(dets, hi, pxn)
        tr = d["truth"]
        want = [t for t in tr if lo <= t["D"] <= hi and alo <= t["a"] <= ahi]
        rods = [t for t in tr if "L" in t["size"]]
        print("=== ", fn, "A_pop", a_pop, "res a_pop", d["res"].get("rod_aspect_population"), "px", round(pxn, 3))
        # scatter vs truth on rods with true D in 30-80
        rows = []
        for (x, y, e, a, de, ar, l, w, fl, dp) in dets:
            best, bd = None, 1e9
            for t in rods:
                dist = math.hypot(t["x"] - x, t["y"] - y)
                if dist < bd:
                    best, bd = t, dist
            if best is not None and bd < 0.3 * best["D"] + 3 and 30 <= best["D"] <= 80 and l / w >= ROD_EL and fl >= ROD_FILL:
                rows.append((best["D"], best["size"]["d"], best["size"]["L"], w, l, fl, de))
        rows = np.array(rows)
        if len(rows):
            print("  n on-rod dets", len(rows), " w-d mean %.2f sd %.2f | l/L median %.3f p10 %.3f p90 %.3f" % (
                (rows[:, 3] - rows[:, 1]).mean(), (rows[:, 3] - rows[:, 1]).std(), np.median(rows[:, 4] / rows[:, 2]),
                np.percentile(rows[:, 4] / rows[:, 2], 10), np.percentile(rows[:, 4] / rows[:, 2], 90)))
        for var in ("cur", "len", "geo", "free"):
            pos = []
            for (x, y, e, a, de, ar, l, w, fl, dp) in dets:
                if l > max(300, 3 * hi):
                    continue
                eqd, asp = classify(var, ar, l, w, fl, pxn, a_pop)
                if not (lo <= eqd <= hi):
                    continue
                if not (asp >= alo / 1.2 and asp <= ahi * 1.2):
                    continue
                if abs(x - d["x0y0"][0] * 1e9) > 3000 or abs(y - d["y0y0"][1] * 1e9 if False else y - d["x0y0"][1] * 1e9) > 3000:
                    continue
                pos.append((x, y))
            print("  variant %-5s F1 %.3f tp %d found %d true %d" % ((var,) + f1_of(pos, want)))
