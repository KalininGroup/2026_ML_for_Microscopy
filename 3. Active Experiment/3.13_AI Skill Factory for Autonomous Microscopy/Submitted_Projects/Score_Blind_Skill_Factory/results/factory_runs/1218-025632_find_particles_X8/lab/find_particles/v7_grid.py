"""Offline grid on saved frames. usage: v7_grid.py seed mode ; mode 'rod': cached wide detection, grid over aspect / size
window; mode 'round': run the detector with several TOL_HI / TOL_LO."""
import importlib.util
import itertools
import math
import pickle
import sys
import warnings
import numpy as np

warnings.simplefilter("ignore")
LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
R = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop3/find_particles/"
sys.path.insert(0, LAB)
import offline_eval as oe

spec = importlib.util.spec_from_file_location("v6", R + "try1/skill.py")
v6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v6)

seed, mode = int(sys.argv[1]), sys.argv[2]
D = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
img, px, par = D["survey"], D["px"], D["params"]
res = D["res"]
P = np.array(res["axes_matrix_P"])
Xc = np.array(res.get("mag_offset_nm", [0, 0]))
ox, oy = D["offset"]
cx0, cy0 = D["truth"]["centre_nm"]
cx, cy = D["centre"]
n = img.shape[0]
dmin, dmax = par["size_nm"]
want_rods = par["aspect"][0] >= 2.0
ps = [p for p in D["particles"] if dmin <= p["equivalent_diameter_nm"] <= dmax and par["aspect"][0] <= oe.aspect(p) <= par["aspect"][1]
      and abs(p["x_nm"] - cx) <= 3000 and abs(p["y_nm"] - cy) <= 3000]


def f1_of(objs):
    found = []
    for (cr, cc, d, asp) in objs:
        q0 = np.array([cr - (n - 1) / 2.0, cc - (n - 1) / 2.0])
        X = -px * (P.T @ q0) - Xc
        if abs(X[0]) > 3000 or abs(X[1]) > 3000:
            continue
        found.append((cx0 + X[0] + ox, cy0 + X[1] + oy))
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i)
                tp += 1
                break
    prec = tp / len(found) if found else 0.0
    rec = tp / len(ps) if ps else 1.0
    return len(found), tp, prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


if mode == "rod":
    v6.TOL_LO, v6.TOL_HI = 0.3, 4.0
    objs, nall, mad, inf = v6._detect(img, px, dmin, dmax, True, 0.0)
    print("seed", seed, par, "cached", len(objs), "true", len(ps), flush=True)
    for amin, lo, hi in itertools.product((1.6, 2.0, 2.3, 2.55), (0.7, 0.8, 0.9), (1.0, 1.1, 1.3)):
        sel = [o for o in objs if o[3] >= amin and lo * dmin <= o[2] <= hi * dmax]
        print(" asp>=%.2f d in [%.1f, %.1f] x range: returned %d tp %d prec %.2f rec %.2f f1 %.3f" % ((amin, lo, hi) + f1_of(sel)), flush=True)
else:
    for lo, hi in ((0.9, 1.1), (0.9, 1.0), (0.9, 0.95), (0.8, 1.0)):
        v6.TOL_LO, v6.TOL_HI = lo, hi
        asp_sel = max(1.7, 1.1 * par["aspect"][1])
        objs, nall, mad, inf = v6._detect(img, px, dmin, dmax, False, asp_sel)
        print(" seed", seed, "TOL", lo, hi, "returned %d tp %d prec %.2f rec %.2f f1 %.3f" % f1_of(objs), "true", len(ps), flush=True)
