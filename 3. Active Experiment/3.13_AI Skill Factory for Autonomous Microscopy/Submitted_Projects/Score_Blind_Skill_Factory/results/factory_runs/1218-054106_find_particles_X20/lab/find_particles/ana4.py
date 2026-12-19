"""Offline sweep of acceptance rules on saved detections (ground truth only for scoring)."""
import math
import pickle
import sys
import numpy as np
from ana2 import f1_of, load

FORE = math.sqrt(3) / 2


def variants(dets, pxn, lo, hi, alo, ahi):
    """yield name -> list of (x, y) for several rules"""
    D = dets
    rod = (D[:, 6] / np.maximum(D[:, 7], 1e-6) >= 1.8) & (D[:, 8] >= 0.55) & (D[:, 7] / pxn >= 2.0)
    # population aspect of resolved rods
    sel = rod & (D[:, 7] / pxn >= 5) & (D[:, 4] >= 25)
    asp = D[sel, 6] / D[sel, 7]
    out = {}
    base_eqd = D[:, 2]
    base_a = D[:, 3]
    for name, dcalc in (("cur", None), ("popA", "pop"), ("pop70", "pop70"), ("pop90", "pop90"), ("popNF", "popNF")):
        eqd = base_eqd.copy(); a = base_a.copy()
        if dcalc == "nofore":
            eqd[rod] = (1.5 * D[rod, 7] ** 2 * D[rod, 6]) ** (1 / 3); a[rod] = D[rod, 6] / D[rod, 7]
        if dcalc and dcalc.startswith("pop") and len(asp) > 10:
            A = np.percentile(asp, {"pop": 80, "pop70": 70, "pop90": 90, "popNF": 80}[dcalc])
            fo = 1.0 if dcalc == "popNF" else FORE
            res = rod & (D[:, 7] / pxn >= 5)
            ll = np.maximum(D[res, 6], A * D[res, 7] * fo)
            eqd[res] = (1.5 * D[res, 7] ** 2 * ll / fo) ** (1 / 3)
            a[res] = ll / fo / D[res, 7]
        for flo in (1.0,):
            for ga in (1.2,):
                ok = (eqd >= lo * flo) & (eqd <= hi) & (a >= alo / ga) & (a <= ahi * 1.2)
                out[(name, flo, ga)] = [(q[0], q[1]) for q in D[ok]]
    return out, (np.percentile(asp, [50, 80, 90]) if len(asp) else None)


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]]
    tab = {}
    for seed in seeds:
        d = load(seed)
        lo, hi = d["params"]["size_nm"]
        alo, ahi = d["params"]["aspect"]
        x0, y0 = [v * 1e9 for v in d["x0y0"]]
        dets = np.array(d["dets"], dtype=float)
        inbox = (np.abs(dets[:, 0] - x0) <= 3000) & (np.abs(dets[:, 1] - y0) <= 3000)
        dets = dets[inbox]
        want = [t for t in d["truth"] if lo <= t["D"] <= hi and alo <= t["a"] <= ahi]
        pxn = d["px"] * 1e9
        v, ap = variants(dets, pxn, lo, hi, alo, ahi)
        print("seed", seed, "px", round(pxn, 2), "pop aspect pct 50/80/90", ap)
        for k, f in v.items():
            tab.setdefault(k, []).append(f1_of(f, want))
    print("rule (variant, lo factor, aspect divisor): per-seed F1 | mean | min")
    for k, rs in sorted(tab.items(), key=lambda kv: -np.mean([r[3] for r in kv[1]])):
        f = [r[3] for r in rs]
        print(k, " ".join("%.3f(%d/%d/%d)" % (r[3], r[0], r[1], r[2]) for r in rs), "| mean %.3f min %.3f" % (np.mean(f), np.min(f)))
