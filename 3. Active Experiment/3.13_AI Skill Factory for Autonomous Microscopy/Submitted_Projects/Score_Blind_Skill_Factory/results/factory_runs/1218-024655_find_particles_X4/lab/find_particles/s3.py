"""offline sweep: SOL_MIN x SIZE_SCATTER x rod_asp on the saved 9-tile data."""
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
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "e2_seed%d.pkl" % seed, "rb"))
tiles = [dict(ij=t[0], x=t[1].astype(float)) for t in d["tiles"]]
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
ox, oy = d["offset"]; T = d["T"]; cx, cy = d["x0y0"]
want = [p for p in T if lo <= p[2] <= hi and alo <= p[3] <= ahi]
print("seed", seed, d["params"], "true", len(want))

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

mod.RULE["l_max"] = 1500.0
for sol, rod_asp, scat in itertools.product([0.9, 0.85, 0.8, 0.7, 0.0], [1.6, 1.3], [1.1, 1.2]):
    mod.SOL_MIN = sol; mod.RULE["rod_asp"] = rod_asp; mod.SIZE_SCATTER = scat
    res = mod._analyse(tiles, d["px"], 1024, cx, cy, d["params"]["size_nm"], d["params"]["aspect"])
    f1, nf, tp = f1_of(res["positions_nm"])
    print("  sol %.2f rod_asp %.2f scat %.2f: found %3d matched %3d / %3d F1 %.3f" % (sol, rod_asp, scat, nf, tp, len(want), f1), flush=True)
