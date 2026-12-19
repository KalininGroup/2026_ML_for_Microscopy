import sys, pickle, math, importlib.util, time
import numpy as np
LAB = "results/factory_runs/1218-041416_find_particles_X12/lab/find_particles/"
path = sys.argv[1]
args = sys.argv[2:]
sets = [a for a in args if "=" in a]
seeds = [int(s) for s in args if "=" not in a] if False else [int(s) for s in args if "=" not in s] or [418, 449, 251]
spec = importlib.util.spec_from_file_location("cand", path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
for a in sets:
    k, v = a.split("=")
    setattr(mod, k, float(v))
    print("set", k, v)
for seed in seeds:
    o = pickle.load(open(LAB + "exp2_seed%d.pkl" % seed, "rb"))
    tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in o["tiles"]]
    x0, y0 = o["x0y0"]
    t0 = time.time()
    res = mod._analyse(tiles, o["px"], o["n"], x0, y0, o["params"]["size_nm"], o["params"]["aspect"], True)
    dt = time.time() - t0
    lo, hi = o["params"]["size_nm"]; alo, ahi = o["params"]["aspect"]
    ps = [t for t in o["truth"] if lo <= t["D"] <= hi and alo <= t["asp"] <= ahi]
    used = set(); tp = 0
    pos = res["positions_nm"]
    for x, y in pos:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1; break
    P = tp / len(pos) if pos else 0; R = tp / len(ps) if ps else 1
    F = 2 * P * R / (P + R) if P + R else 0
    print("seed %d %s: true %d found %d tp %d P %.3f R %.3f F1 %.3f  (%.1fs) kinds %s" % (seed, o["params"]["size_nm"], len(ps), len(pos), tp, P, R, F, dt, res.get("n_kinds")), flush=True)
