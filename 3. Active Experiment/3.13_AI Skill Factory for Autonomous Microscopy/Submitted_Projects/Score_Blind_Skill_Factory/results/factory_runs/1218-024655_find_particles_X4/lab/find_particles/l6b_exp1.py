"""Loop 6 try 2, experiment 1: run the loop6 try1 skill in debug mode on several seeds (one twin session), save the
detections, the tiles and the ground truth (development only) for offline analysis."""
import importlib.util
import pickle
import sys

import numpy as np

from factory.twin import twin, bench

SEEDS = [int(s) for s in sys.argv[1:]]
SK = "results/factory_runs/1218-024655_find_particles_X4/loop6/find_particles/try1/skill.py"
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"

spec = importlib.util.spec_from_file_location("skill_l6t1", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    for SEED in SEEDS:
        params, truth = sk.prepare(m, "find_particles", SEED)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3300, cy - 3300, cx + 3300, cy + 3300)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        allp = []
        for p in ps:
            s = p["size_nm"]
            allp.append(dict(x=p["x_nm"] + 0.0, y=p["y_nm"] + 0.0, D=p["equivalent_diameter_nm"],
                             asp=(s["L"] / max(s.get("d", 1.0), 1e-6)) if "L" in s else 1.0, size=s,
                             kind=p.get("kind", p.get("material", None))))
        pickle.dump(dict(params=params, truth=truth, ox=ox, oy=oy, particles=allp, res=res, ok=ok, det=det),
                    open(LAB + "l6b_s%d.pkl" % SEED, "wb"))
        print(SEED, params, ok, det)
        print({k: v for k, v in res.items() if k not in ("tiles", "detections", "positions_nm")})
        print(ps[0])
