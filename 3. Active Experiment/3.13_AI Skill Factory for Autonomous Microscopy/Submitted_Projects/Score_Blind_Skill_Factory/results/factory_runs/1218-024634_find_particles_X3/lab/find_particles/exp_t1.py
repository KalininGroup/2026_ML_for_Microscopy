import sys, os, json, math, importlib.util, pickle
sys.path.insert(0, os.getcwd())
import numpy as np
from factory.twin import twin, bench

R = "results/factory_runs/1218-024634_find_particles_X3/"
SK = R + "loop2/find_particles/try1/skill.py"
OUT = R + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("t1", SK)
t1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t1)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        before = sk.metrics(m)
        res = t1.run(m, debug=True, **params)
        after = sk.metrics(m)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]; cx += ox; cy += oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        keep = {k: v for k, v in res.items() if k not in ("tiles", "detections", "positions_nm")}
        print("seed", seed, params, ok, det)
        print(json.dumps(keep, default=float)[:1500])
        print("defocus before/after", before["defocus_nm"], after["defocus_nm"], "res", res["seconds"])
        pickle.dump(dict(allp=allp, ox=ox, oy=oy, params=params, tiles=res["tiles"], px=res["px"], x0y0=res["x0y0"],
                         pos=res["positions_nm"], truth=truth), open(OUT + "t1_seed%d.pkl" % seed, "wb"))
