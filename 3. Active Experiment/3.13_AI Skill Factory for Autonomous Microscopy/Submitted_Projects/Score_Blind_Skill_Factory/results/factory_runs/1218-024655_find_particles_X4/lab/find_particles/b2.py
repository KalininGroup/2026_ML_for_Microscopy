import importlib.util, json, math, pickle, sys
import numpy as np
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t2", "<repo>/results/factory_runs/1218-024655_find_particles_X4/loop3/find_particles/try2/skill.py")
t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
sk = bench()
out = {}
with twin(slot=19) as port:
    for seed in (432, 329, 86):
        m = sk.connect(port)
        params, truth = sk.prepare(m, "find_particles", seed)
        res = t2.run(m, debug=True, **params)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        rows = [(p["x_nm"] - ox, p["y_nm"] - oy, p["equivalent_diameter_nm"], p["size_nm"], p.get("material")) for p in ps]
        tiles = res.pop("tiles", None)
        grids = res.pop("grids", None)
        out[seed] = dict(params=params, det=res["detections"], truth=rows, check=det, grids=grids,
                         summary={k: v for k, v in res.items() if k not in ("detections", "positions_nm")})
        print(seed, params, ok, det, {k: v for k, v in out[seed]["summary"].items()})
pickle.dump(out, open(LAB + "b2.pkl", "wb"))
