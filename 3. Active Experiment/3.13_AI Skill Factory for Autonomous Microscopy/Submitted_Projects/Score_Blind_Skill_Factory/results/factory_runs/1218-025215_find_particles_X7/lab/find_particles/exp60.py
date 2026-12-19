"""Run a skill (debug) on seeds in one twin session; dump candidates + truth (development only).
usage: exp60.py SKILL_PATH TAG seed [seed...]"""
import sys, importlib.util, json, time, math
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = sys.argv[1]
TAG = sys.argv[2]
spec = importlib.util.spec_from_file_location("sk_t", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[3:]]

with twin(slot=27) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, "time %.1f" % dt, ok, det)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        rows = [[p["x_nm"] - ox, p["y_nm"] - oy, p["equivalent_diameter_nm"], sk._aspect(p)] for p in ps]
        cands = out.get("debug_candidates", [])
        keys = ["x", "y", "eq", "d_area", "aspect", "rect", "edge", "area_px", "z", "weak", "interior", "d_mf",
                "centrality", "n_views", "n_good_views"]
        cl = [[float(d.get(k, 0)) for k in keys] for d in cands]
        eqv = [[float(v) for v in d.get("eq_views", [])] for d in cands]
        info = {k: v for k, v in out.items() if k not in ("debug_candidates", "positions_nm")}
        json.dump({"truth": rows, "cands": cl, "keys": keys, "eqv": eqv, "params": params, "check": det,
                   "p0": list(truth["centre_nm"]), "positions": out["positions_nm"], "info": info},
                  open(LAB + "%s_s%d.json" % (TAG, seed), "w"), default=float)
        print({k: info[k] for k in info if k in ("n_images", "n_tiles", "registration_min_z", "error",
                                                  "unregistered_tiles", "magnification", "n_candidates")})
