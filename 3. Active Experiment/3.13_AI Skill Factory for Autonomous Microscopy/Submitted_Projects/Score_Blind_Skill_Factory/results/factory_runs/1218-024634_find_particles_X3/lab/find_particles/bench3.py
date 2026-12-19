"""offline bench: cached detections of a skill's _analyse on the pickled tiles; re-classify with variants; F1 for 6 queries."""
import pickle, sys, math, importlib.util, os
import numpy as np
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
SK = sys.argv[1]
tag = sys.argv[2]
sets = sys.argv[3]
spec = importlib.util.spec_from_file_location("sk", SK)
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
for kv in (sets.split(",") if sets != "-" else []):
    k, v = kv.split("="); setattr(sk, k, float(v))
queries = [((10, 30), (1, 1.6)), ((20, 60), (1, 1.6)), ((40, 120), (1, 1.6)), ((10, 30), (3, 50)), ((20, 60), (3, 50)), ((40, 120), (3, 50))]


def asp(p):
    s = p["size_nm"]
    return s["L"] / s["d"] if "L" in s else 1.0


def f1_of(pos, ps, ox, oy):
    used, tp = set(), 0
    for x, y in pos:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x_nm"] - ox - x, p["y_nm"] - oy - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(pos) if pos else 0.0
    rec = tp / len(ps) if ps else 1.0
    return len(ps), len(pos), tp, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


tot = []
for seed in [int(s) for s in sys.argv[4:]]:
    d = pickle.load(open(OUT + "exp1_seed%d.pkl" % seed, "rb"))
    cf = OUT + "cache_%s_%d.pkl" % (tag, seed)
    x0, y0 = d["x0y0"]
    allp = d["allp"]; ox, oy = d["ox"], d["oy"]
    for qi, (size, aspect) in enumerate(queries):
        ps = [p for p in allp if size[0] <= p["equivalent_diameter_nm"] <= size[1] and aspect[0] <= asp(p) <= aspect[1]]
        tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
        n = tiles[0]["x"].shape[0]
        r = sk._analyse(tiles, d["px"], n, x0, y0, size, aspect, False)
        pos = r["positions_nm"]
        nt, nf, tp, f1 = f1_of(pos, ps, ox, oy)
        tot.append(f1)
        print("seed %d q%d size %s asp %s: true %d found %d matched %d F1 %.3f" % (seed, qi, size, aspect, nt, nf, tp, f1), flush=True)
print("mean F1 %.3f ; pass(>=0.6) %d/%d" % (np.mean(tot), sum(1 for f in tot if f >= 0.6), len(tot)))
