import pickle, math
import numpy as np
LAB = "<repo>/results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
out = pickle.load(open(LAB + "b2.pkl", "rb"))
def asp(s):
    return s["L"] / s["d"] if "L" in s else 1.0
for seed, o in out.items():
    g = np.concatenate([v.ravel() for v in o["grids"].values()])
    ref = o["summary"]["film_grain_level"]
    print(seed, "grid/ref percentiles 1,5,10,25,50,75,90,99:", np.percentile(g / ref, [1, 5, 10, 25, 50, 75, 90, 99]).round(3))
    # per tile quantiles
    for k, v in o["grids"].items():
        print("  tile", k, "p5 %.3f p50 %.3f p95 %.3f min %.3f" % tuple(np.percentile(v / ref, [5, 50, 95]).tolist()[:1] + [np.percentile(v / ref, 50), np.percentile(v / ref, 95), (v / ref).min()]))
    lo, hi = o["params"]["size_nm"]; alo, ahi = o["params"]["aspect"]
    truth = o["truth"]
    ps = [t for t in truth if lo <= t[2] <= hi and alo <= asp(t[3]) <= ahi]
    # det columns: x, y, eqd, a, de, dA, L, W, dark, tex
    ret = [d for d in o["det"] if lo <= d[2] <= hi and alo <= d[3] <= ahi and d[6] <= 600]
    tp, fp = [], []
    used = set()
    for d in ret:
        hit = None
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p[0] - d[0], p[1] - d[1]) <= 0.5 * p[2] + 5:
                hit = i; break
        if hit is None:
            fp.append(d[9])
        else:
            used.add(hit); tp.append(d[9])
    print(seed, "returned", len(ret), "TP", len(tp), "FP", len(fp))
    print("  tex_min TP pct 5/25/50/75/95:", np.percentile(tp, [5, 25, 50, 75, 95]).round(3) if tp else None)
    print("  tex_min FP pct 5/25/50/75/95:", np.percentile(fp, [5, 25, 50, 75, 95]).round(3) if fp else None)
    # F1 as a function of threshold
    for thr in (0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0):
        tpn = sum(1 for v in tp if v >= thr); n = sum(1 for v in tp + fp if v >= thr)
        print("   thr %.2f  found %d matched %d  F1 %.3f" % (thr, n, tpn, 2 * tpn / (n + len(ps))))
