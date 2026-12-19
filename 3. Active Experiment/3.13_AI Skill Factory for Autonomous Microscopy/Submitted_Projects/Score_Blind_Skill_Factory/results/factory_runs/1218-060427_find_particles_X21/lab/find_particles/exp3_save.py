"""Experiment 3: run the try1 skill on a few seeds, capture the registered tiles (inputs of _analyse) and the truth,
and pickle them so that detection / classification variants can be scored offline (no more twin time)."""
import importlib.util
import pickle
import sys

import numpy as np

from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-060427_find_particles_X21/lab/find_particles"
SK = "<repo>/results/factory_runs/1218-060427_find_particles_X21/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try1", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

cap = {}
orig = mod._analyse


def wrap(tiles, px, n, x0, y0, size_nm, aspect, step_nm, debug=False, reg=None, cache=None):
    cap["args"] = dict(tiles=[dict(ij=t["ij"], cmd=t["cmd"], x=t["x"].astype(np.float32)) for t in tiles], px=px, n=n,
                       x0=x0, y0=y0, size_nm=size_nm, aspect=aspect, step_nm=step_nm,
                       reg={k: v for k, v in reg.items() if k in ("off", "linked", "gain", "axes_ok", "N", "Rimg", "ux", "uy", "notes", "eqs")})
    return orig(tiles, px, n, x0, y0, size_nm, aspect, step_nm, debug, reg=reg, cache=cache)


mod._analyse = wrap
seeds = [int(s) for s in sys.argv[1:]]
sk = bench()
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        ps_all = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        ps_all = [dict(x_nm=p["x_nm"], y_nm=p["y_nm"], D=p["equivalent_diameter_nm"], A=sk._aspect(p), s=dict(p["size_nm"]))
                  for p in ps_all]
        check = sk.check(m, "find_particles", params, truth, res)
        print("SEED", seed, params, check[1], "passed", check[0], "t=%.1f" % res.get("seconds", -1), "imgs", res.get("n_images"),
              "f0", res.get("focus_offset_um"), flush=True)
        pickle.dump(dict(seed=seed, params=params, ox=ox, oy=oy, truth=ps_all, cap=cap["args"], res_pos=res["positions_nm"],
                         check=check[1]), open("%s/seed%d.pkl" % (LAB, seed), "wb"))
