"""Offline: loop6/try1 skill _analyse on saved tiles of l6_s<seed>.pkl for a given EDGE_PX. usage: seed edge_px"""
import importlib.util
import math
import pickle
import sys

import numpy as np

SEED = int(sys.argv[1]); EDGE = float(sys.argv[2])
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
d = pickle.load(open(LAB + "l6_s%d.pkl" % SEED, "rb"))
spec = importlib.util.spec_from_file_location("skill_l6t1", "results/factory_runs/1218-024655_find_particles_X4/loop6/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
res = d["res"]; P = d["params"]; ox, oy = d["ox"], d["oy"]
tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in res["tiles"]]
px = res["px"]; x0, y0 = res["x0y0"]
mod.K_FALLBACK = res["halo_k_nm_per_um"]
mod.EDGE_PX = EDGE
out = mod._analyse(tiles, px, 1024, x0, y0, P["size_nm"], P["aspect"], None, 3.3, 1.0, [], False)
ps = d["particles"]
tx = np.array([p["x"] for p in ps]); ty = np.array([p["y"] for p in ps])
Dd = np.array([p["D"] for p in ps]); A = np.array([p["asp"] for p in ps])
sel = [i for i in range(len(ps)) if P["size_nm"][0] <= Dd[i] <= P["size_nm"][1] and P["aspect"][0] <= A[i] <= P["aspect"][1]
       and abs(tx[i] - ox - x0 * 1e9) <= 3000 and abs(ty[i] - oy - y0 * 1e9) <= 3000]
found = [(v[0] + ox, v[1] + oy) for v in out["positions_nm"]]
used = set(); tp = 0
for x, y in found:
    for i in sel:
        if i not in used and math.hypot(tx[i] - x, ty[i] - y) <= 0.5 * Dd[i] + 5:
            used.add(i); tp += 1; break
print("seed", SEED, "edge_px", EDGE, "true", len(sel), "found", len(found), "matched", tp, "F1 %.3f" % (2 * tp / max(len(found) + len(sel), 1)),
      "by_margin", out["n_returned_only_by_edge_margin"])
