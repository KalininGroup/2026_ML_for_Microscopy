import importlib.util
import math
import pickle
import sys

import numpy as np

LAB = "<repo>/results/factory_runs/1218-051538_find_particles_X18/lab/find_particles/"
SKILL = "<repo>/results/factory_runs/1218-051538_find_particles_X18/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_try2", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for seed in [int(s) for s in sys.argv[1:]]:
    d = pickle.load(open(LAB + "seed%d.pkl" % seed, "rb"))
    tiles = [dict(ij=ij, cmd=(0, 0), x=arr.astype(np.float64)) for ij, arr in d["tiles"]]
    x0, y0 = d["x0y0"]
    cov = np.zeros(1000); cov[:int(1000 * d["res"]["coverage"])] = 1
    res = mod._analyse(tiles, d["geo"], d["px"], d["n"], x0, y0, d["params"]["size_nm"], d["params"]["aspect"], cov, False)
    prm = d["params"]
    want = [p for p in d["truth"] if prm["size_nm"][0] <= p["D"] <= prm["size_nm"][1] and prm["aspect"][0] <= p["a"] <= prm["aspect"][1]]
    used, tp = set(), 0
    for q in res["positions_nm"]:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p["x"] - q[0], p["y"] - q[1]) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1
                break
    nf = len(res["positions_nm"])
    pr = tp / nf if nf else 0.0; rc = tp / len(want)
    print("seed", seed, "old", d["check"]["matched"], "/", d["check"]["found"], "-> new matched", tp, "found", nf, "of", len(want),
          "F1 %.3f (old %.3f)" % (2 * pr * rc / (pr + rc) if pr + rc else 0.0, d["check"]["f1"]), res["rejected_by_cut"])
