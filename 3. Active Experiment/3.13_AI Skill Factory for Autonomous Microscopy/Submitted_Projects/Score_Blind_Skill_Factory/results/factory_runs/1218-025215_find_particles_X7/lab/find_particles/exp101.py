"""Loop5 try1: run loop5 try0 skill on one seed with debug candidates + truth (ground truth only for analysis).
usage: exp101.py seed [skill_path]"""
import sys, importlib.util, json
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = sys.argv[2] if len(sys.argv) > 2 else "results/factory_runs/1218-025215_find_particles_X7/loop5/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("sk_t", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1])
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    out = mod.run(m, debug=True, **params)
    ok, det = sk.check(m, "find_particles", params, truth, out)
    print(seed, params, ok, det)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    rows = [[p["x_nm"] - ox, p["y_nm"] - oy, p["equivalent_diameter_nm"], sk._aspect(p)] for p in ps]
    kc = [{k: (float(v) if not isinstance(v, (list, tuple)) else [float(u) for u in v]) for k, v in d.items()
           if k in ("x", "y", "eq", "aspect", "z", "weak", "centrality", "n_views", "n_good_views", "edge", "eq_views")}
          for d in out["debug_candidates"]]
    json.dump({"truth": rows, "params": params, "kept": kc, "check": det,
               "info": {k: v for k, v in out.items() if k not in ("debug_candidates", "positions_nm")},
               "positions": out["positions_nm"]}, open(LAB + "exp101_s%d.json" % seed, "w"), default=float)
    print(len(kc), len(out["positions_nm"]))
