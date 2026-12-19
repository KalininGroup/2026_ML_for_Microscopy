"""Experiment 1: run try0 skill (debug=True) on a few seeds, save the tiles, the detections and the ground truth
(ground truth is for development only: finding causes)."""
import importlib.util
import json
import pickle
import sys
import time

import numpy as np

from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-054106_find_particles_X20/lab/find_particles/"
SKILL = "<repo>/results/factory_runs/1218-054106_find_particles_X20/loop1/find_particles/try0/skill.py"
seeds = [int(s) for s in sys.argv[1:]] or [60, 153, 284, 214]

spec = importlib.util.spec_from_file_location("skill_try0", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
with twin(slot=29) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        res = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, res)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        tr = []
        for p in allp:
            s = p["size_nm"]
            a = sk._aspect(p)
            tr.append(dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, D=p["equivalent_diameter_nm"], a=a, size=dict(s),
                           shape=p.get("shape", p.get("kind")), keys=list(p.keys())))
        tiles = res.pop("tiles", None)
        np.savez_compressed(LAB + "tiles_seed%d.npz" % seed,
                            **{("t%d_%d_%d" % (k, t[0][0], t[0][1])): t[1] for k, t in enumerate(tiles)})
        out = dict(seed=seed, params=params, check=det, seconds=dt, truth=tr, res={k: v for k, v in res.items()
                   if k not in ("detections",)}, dets=res.get("detections"), offset=(ox, oy), x0y0=res.get("x0y0"),
                   px=res.get("px"), grid=[t[0] for t in tiles])
        pickle.dump(out, open(LAB + "exp1_seed%d.pkl" % seed, "wb"))
        print(seed, params, det, round(dt, 1), "n_dets", len(res.get("detections", [])), flush=True)
        print("  truth example keys", tr[0]["keys"], tr[0]["size"], tr[0]["shape"], flush=True)
