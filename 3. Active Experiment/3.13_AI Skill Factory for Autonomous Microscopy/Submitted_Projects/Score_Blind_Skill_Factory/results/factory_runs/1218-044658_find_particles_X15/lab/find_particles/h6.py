"""offline: full _analyse with several ROD_LOW_TOL on saved tiles of 278 / 482 / 181 (rods 40-120 nm)"""
import sys, pickle, math
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles")
import h1
path = sys.argv[1]
mod = h1.load(path)
vals = [float(v) for v in sys.argv[2:]] or [1.0, 1.03, 1.05, 1.08, 1.1]
# seed 181 (older format)
d181 = pickle.load(open(h1.LAB + "seed181.pkl", "rb"))
tiles181 = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d181["tiles"]]
lo, hi = d181["params"]["size_nm"]; alo, ahi = d181["params"]["aspect"]
want181 = [t for t in d181["truth"] if lo <= t[2] <= hi and alo <= t[3] <= ahi]


def score181(pos):
    used, tp = set(), 0
    for x, y in pos:
        for i, t in enumerate(want181):
            if i not in used and math.hypot(t[0] - x, t[1] - y) <= 0.5 * t[2] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(pos) if pos else 0; rec = tp / len(want181)
    return tp, len(pos), len(want181), round(2 * prec * rec / (prec + rec) if prec + rec else 0, 3)


for v in vals:
    mod.ROD_LOW_TOL = v
    row = []
    for seed in (278, 482):
        pk = pickle.load(open(h1.LAB + "exp1_%d.pkl" % seed, "rb"))
        z = np.load(h1.LAB + "tiles_%d.npz" % seed)
        tiles = [dict(ij=ij, x=z["t%d" % k].astype(np.float64)) for k, ij in enumerate(pk["ij"])]
        res = mod._analyse(tiles, pk["px"], tiles[0]["x"].shape[0], pk["x0y0"][0], pk["x0y0"][1], pk["params"]["size_nm"], pk["params"]["aspect"], 2164.7, False)
        row.append((seed, h1.score(pk, [tuple(p) for p in res["positions_nm"]])))
    tl = [dict(ij=t["ij"], x=t["x"].copy()) for t in tiles181]
    res = mod._analyse(tl, d181["px"], tl[0]["x"].shape[0], d181["x0y0"][0], d181["x0y0"][1], d181["params"]["size_nm"], d181["params"]["aspect"], 2164.7, False)
    row.append((181, score181([tuple(p) for p in res["positions_nm"]])))
    print("ROD_LOW_TOL", v, row, flush=True)
