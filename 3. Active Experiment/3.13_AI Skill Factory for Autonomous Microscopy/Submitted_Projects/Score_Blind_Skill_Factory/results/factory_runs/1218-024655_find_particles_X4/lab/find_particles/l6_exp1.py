"""Experiment 1 (loop 6 try 1): run the loop-5 try-3 skill on one seed in debug mode, save prepped tiles, the
detections and the ground truth (development only) so that detection variants can be tested offline."""
import importlib.util
import json
import pickle
import sys

import numpy as np

from factory.twin import twin, bench

SEED = int(sys.argv[1])
SK = "results/factory_runs/1218-024655_find_particles_X4/loop5/find_particles/try3/skill.py"
OUT = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/l6_s%d.pkl" % SEED

spec = importlib.util.spec_from_file_location("skill_l5t3", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", SEED)
    print(params)
    res = mod.run(m, debug=True, **params)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3300, cy - 3300, cx + 3300, cy + 3300)
    ok, det = sk.check(m, "find_particles", params, truth, res)
    print(ok, det)
    allp = []
    for p in ps:
        s = p["size_nm"]
        allp.append(dict(x=p["x_nm"] + 0.0, y=p["y_nm"] + 0.0, D=p["equivalent_diameter_nm"],
                         asp=(s["L"] / max(s.get("d", 1.0), 1e-6)) if "L" in s else 1.0, size=s,
                         kind=p.get("kind", p.get("material", None))))
    pickle.dump(dict(params=params, truth=truth, ox=ox, oy=oy, particles=allp, res=res, ok=ok, det=det), open(OUT, "wb"))
    print({k: v for k, v in res.items() if k not in ("tiles", "detections", "positions_nm")})
    print(ps[0])
