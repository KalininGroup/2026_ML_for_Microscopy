import sys, os, pickle, math, importlib.util
sys.path.insert(0, os.getcwd())
import numpy as np
from scipy import ndimage as ndi
R = "results/factory_runs/1218-024634_find_particles_X3/"
spec = importlib.util.spec_from_file_location("t1", R + "loop2/find_particles/try1/skill.py")
t1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t1)
thin_lim = float(sys.argv[1]); gap = float(sys.argv[2])
seeds = [int(s) for s in sys.argv[3:]]


def thin(rr, cc):
    m = np.zeros((rr.max() - rr.min() + 3, cc.max() - cc.min() + 3), dtype=bool)
    m[rr - rr.min() + 1, cc - cc.min() + 1] = True
    return float(ndi.distance_transform_edt(m).max()) < thin_lim


t1._thin = thin
orig = t1._detect
t1._detect = lambda x, px, **kw: orig(x, px, gap_compact_nm=gap, **kw)


def asp(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


tot = []
for seed in seeds:
    d = pickle.load(open(R + "lab/find_particles/t1_seed%d.pkl" % seed, "rb"))
    tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
    x0, y0 = d["x0y0"]; allp = d["allp"]; ox, oy = d["ox"], d["oy"]
    size, aspect = d["params"]["size_nm"], d["params"]["aspect"]
    r = t1._analyse(tiles, d["px"], tiles[0]["x"].shape[0], x0, y0, size, aspect)
    ps = [p for p in allp if size[0] <= p["equivalent_diameter_nm"] <= size[1] and aspect[0] <= asp(p) <= aspect[1]]
    used, tp = set(), 0
    for x, y in r["positions_nm"]:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x_nm"] - ox - x, p["y_nm"] - oy - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i); tp += 1
                break
    nf = len(r["positions_nm"])
    prec = tp / nf if nf else 0.0; rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    tot.append(f1)
    print("seed %d %s %s true %d found %d matched %d F1 %.3f" % (seed, size, aspect, len(ps), nf, tp, f1), flush=True)
print("thin_lim", thin_lim, "gap", gap, "mean F1 %.3f" % np.mean(tot))
