"""offline sweep of the class gates on saved 9-tile data (e2 pickles), with _detect cached."""
import sys, importlib.util, pickle, math, itertools
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t1", "results/factory_runs/1218-024655_find_particles_X4/loop2/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
_orig = mod._detect
_cache = {}
def cached(x, px, **kw):
    k = (id(x), px)
    if k not in _cache:
        _cache[k] = _orig(x, px, **kw)
    return _cache[k]
mod._detect = cached

for seed in [int(a) for a in sys.argv[1:]]:
    d = pickle.load(open(LAB + "e2_seed%d.pkl" % seed, "rb"))
    tiles = [dict(ij=t[0], x=t[1].astype(float)) for t in d["tiles"]]
    lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
    ox, oy = d["offset"]
    T = d["T"]
    want = [(p[0], p[1], p[2], p[3], p[4]) for p in T if lo <= p[2] <= hi and alo <= p[3] <= ahi]
    cx, cy = d["x0y0"]
    print("seed", seed, d["params"], "true", len(want))
    # truth stats for wanted
    ds = np.array([w[2] for w in want]); asp = np.array([w[3] for w in want])
    print("  wanted D quantiles", np.round(np.percentile(ds, [0, 25, 50, 75, 100]), 0), "aspect quantiles", np.round(np.percentile(asp, [0, 25, 50, 75, 100]), 1))
    # rod geometry: D = (1.5 d^2 L)^(1/3), a = L/d  -> d = D/(1.5 a)^(1/3), L = a d
    dd = ds / (1.5 * asp) ** (1 / 3.0); LL = asp * dd
    print("  wanted rod width d quantiles", np.round(np.percentile(dd, [0, 25, 50, 75, 100]), 0), "length L", np.round(np.percentile(LL, [0, 25, 50, 75, 100]), 0))
    shapes = {}
    for w in want: shapes[w[4]] = shapes.get(w[4], 0) + 1
    print("  shapes", shapes)

    def f1_of(pos):
        used, tp = set(), 0
        found = [(float(v[0]) + ox, float(v[1]) + oy) for v in pos]
        for x, y in found:
            for i, p in enumerate(want):
                if i not in used and math.hypot(p[0] - x, p[1] - y) <= 0.5 * p[2] + 5:
                    used.add(i); tp += 1
                    break
        P = tp / len(found) if found else 0.0
        R = tp / len(want) if want else 1.0
        return (2 * P * R / (P + R) if P + R else 0.0), len(found), tp

    for rod_asp, lmax, scat in itertools.product([1.6, 1.4, 1.25], [300.0, 600.0, 1500.0], [1.1, 1.25]):
        mod.RULE["rod_asp"] = rod_asp; mod.RULE["l_max"] = lmax; mod.SIZE_SCATTER = scat
        res = mod._analyse(tiles, d["px"], 1024, cx, cy, d["params"]["size_nm"], d["params"]["aspect"])
        f1, nf, tp = f1_of(res["positions_nm"])
        print("  rod_asp %.2f lmax %5.0f scat %.2f: found %3d matched %3d / %3d F1 %.3f" % (rod_asp, lmax, scat, nf, tp, len(want), f1), flush=True)
