"""Offline scoring of detection variants on the tiles saved by exp3_save.py (truth used only for scoring)."""
import importlib.util
import math
import pickle
import sys
import time

import numpy as np

LAB = "<repo>/results/factory_runs/1218-060427_find_particles_X21/lab/find_particles"


def load_mod(path):
    spec = importlib.util.spec_from_file_location("skill_var", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score(pos, truth, params, ox, oy):
    lo, hi = params["size_nm"]
    a_lo, a_hi = params["aspect"]
    ps = [p for p in truth if lo <= p["D"] <= hi and a_lo <= p["A"] <= a_hi]
    used, tp = set(), 0
    for x, y in pos:
        x += ox; y += oy
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1
                break
    nf = len(pos)
    prec = tp / nf if nf else 0.0
    rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, tp, nf, len(ps)


def run_seed(mod, seed, **kw):
    d = pickle.load(open("%s/seed%d.pkl" % (LAB, seed), "rb"))
    c = d["cap"]
    tiles = [dict(ij=t["ij"], cmd=t["cmd"], x=t["x"].astype(np.float64)) for t in c["tiles"]]
    reg = dict(c["reg"])
    t0 = time.time()
    res = mod._analyse(tiles, c["px"], c["n"], c["x0"], c["y0"], c["size_nm"], c["aspect"], c["step_nm"], debug=True,
                       reg=reg, cache={})
    dt = time.time() - t0
    f1, tp, nf, nt = score(res["positions_nm"], d["truth"], d["params"], d["ox"], d["oy"])
    return f1, tp, nf, nt, dt, res, d


if __name__ == "__main__":
    path = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]]
    mod = load_mod(path)
    for s in seeds:
        f1, tp, nf, nt, dt, res, d = run_seed(mod, s)
        print("seed %d %s F1 %.3f matched %d found %d true %d (need %.1f) analysis %.1fs" % (s, d["params"], f1, tp, nf, nt, 0.3 * (nf + nt), dt))
