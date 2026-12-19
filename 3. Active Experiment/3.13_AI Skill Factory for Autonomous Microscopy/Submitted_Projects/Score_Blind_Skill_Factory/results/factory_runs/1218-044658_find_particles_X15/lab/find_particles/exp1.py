"""exp1: run the try0 skill in debug mode on thin 40-120 nm rod seeds, save detections + truth for offline analysis."""
import importlib.util
import pickle
import sys
import math
import numpy as np

from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-044658_find_particles_X15/loop3/find_particles/try0/skill.py"
seeds = [int(s) for s in sys.argv[1:]] or [278]

spec = importlib.util.spec_from_file_location("skill_try0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
with twin(slot=23) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print(seed, params, ok, det, flush=True)
        tl = [(t[0], t[1]) for t in res.get("tiles", [])]
        np.savez_compressed(LAB + "tiles_%d.npz" % seed, **{"t%d" % k: t[1] for k, t in enumerate(res["tiles"])})
        pk = dict(seed=seed, params=params, offset=(ox, oy), centre=(cx, cy), det=det,
                  particles=[dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, D=p["equivalent_diameter_nm"], a=sk._aspect(p),
                                  size=p["size_nm"], raw=p) for p in allp],
                  detections=res.get("detections"), positions=res["positions_nm"], px=res["px"], x0y0=res["x0y0"],
                  ij=[t[0] for t in res["tiles"]],
                  info={k: v for k, v in res.items() if k not in ("tiles", "detections", "positions_nm")})
        pickle.dump(pk, open(LAB + "exp1_%d.pkl" % seed, "wb"))
