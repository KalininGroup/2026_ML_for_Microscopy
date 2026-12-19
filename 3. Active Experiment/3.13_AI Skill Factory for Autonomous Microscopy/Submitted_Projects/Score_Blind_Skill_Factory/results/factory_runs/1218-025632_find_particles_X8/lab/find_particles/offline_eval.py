"""Offline: run _detect of a skill file on the saved survey frame and score against the truth with the grader's rule."""
import importlib.util
import math
import pickle
import sys
import numpy as np

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
R = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop3/find_particles/"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def aspect(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


def score(mod, D):
    res, img, px, parts, par = D["res"], D["survey"], D["px"], D["particles"], D["params"]
    P = np.array(res["axes_matrix_P"])
    Xc = np.array(res.get("mag_offset_nm", [0, 0]))
    ox, oy = D["offset"]
    cx0, cy0 = D["truth"]["centre_nm"]
    dmin, dmax = par["size_nm"]
    want_rods = par["aspect"][0] >= 2.0
    asp_sel = 0.85 * par["aspect"][0] if want_rods else max(1.7, 1.1 * par["aspect"][1])
    if hasattr(mod, "ASP_FRAC") and want_rods:
        asp_sel = mod.ASP_FRAC * par["aspect"][0]
    objs, nall, mad, inf = mod._detect(img, px, dmin, dmax, want_rods, asp_sel)
    n = img.shape[0]
    found = []
    for (cr, cc, d, asp) in objs:
        q0 = np.array([cr - (n - 1) / 2.0, cc - (n - 1) / 2.0])
        X = -px * (P.T @ q0) - Xc
        if abs(X[0]) > 3000 or abs(X[1]) > 3000:
            continue
        found.append((cx0 + X[0] + ox, cy0 + X[1] + oy))
    ps = [p for p in parts if par["size_nm"][0] <= p["equivalent_diameter_nm"] <= par["size_nm"][1]
          and par["aspect"][0] <= aspect(p) <= par["aspect"][1]]
    cx, cy = D["centre"]
    ps = [p for p in ps if abs(p["x_nm"] - cx) <= 3000 and abs(p["y_nm"] - cy) <= 3000]
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i)
                tp += 1
                break
    prec = tp / len(found) if found else 0.0
    rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return len(ps), len(found), tp, f1


if __name__ == "__main__":
    mods = [(sys.argv[i].split("=")[0], load(sys.argv[i].split("=")[1], "m%d" % i)) for i in range(1, len(sys.argv) - 0)
            if "=" in sys.argv[i]]
    seeds = [int(s) for s in sys.argv[1:] if "=" not in s]
    for seed in seeds:
        D = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
        for name, mod in mods:
            print(seed, D["params"], name, "true %d found %d matched %d f1 %.3f" % score(mod, D), flush=True)
