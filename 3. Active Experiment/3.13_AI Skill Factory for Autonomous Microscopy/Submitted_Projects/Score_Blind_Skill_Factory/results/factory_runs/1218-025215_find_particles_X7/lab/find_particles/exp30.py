"""Run the try2 skill (debug) on one seed; dump all candidates + wanted truth in the skill frame; fit frame errors."""
import sys, importlib.util, json, time, math
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_t2", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 175

with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    t0 = time.time()
    out = mod.run(m, debug=True, **params)
    print("time", time.time() - t0)
    ok, det = sk.check(m, "find_particles", params, truth, out)
    print(ok, det)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    rows = []
    for p in ps:
        rows.append([p["x_nm"] - ox, p["y_nm"] - oy, p["equivalent_diameter_nm"], sk._aspect(p)])
    cands = out.get("debug_candidates", [])
    keys = ["x", "y", "eq", "d_area", "aspect", "rect", "edge", "area_px", "z", "weak", "interior", "d_mf", "centrality"]
    cl = [[float(d[k]) for k in keys] for d in cands]
    json.dump({"truth": rows, "cands": cl, "keys": keys, "params": params, "check": det,
               "positions": out["positions_nm"], "info": {k: v for k, v in out.items() if k not in ("debug_candidates", "positions_nm")}},
              open(LAB + "exp30_s%d.json" % seed, "w"), default=float)
    print({k: v for k, v in out.items() if k not in ("debug_candidates", "positions_nm")})
