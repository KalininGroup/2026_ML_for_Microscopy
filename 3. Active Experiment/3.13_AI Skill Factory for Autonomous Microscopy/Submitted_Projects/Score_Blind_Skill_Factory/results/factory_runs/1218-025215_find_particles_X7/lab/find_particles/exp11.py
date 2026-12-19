import sys, importlib.util, json, time, math
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("sk_try3", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 390
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    t0 = time.time()
    out = mod.run(m, debug=True, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, out)
    print("seed", seed, params, "ok", ok, det, "seconds", round(dt, 1))
    print({k: v for k, v in out.items() if k not in ("positions_nm", "debug_candidates")})
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = [p for p in sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
          if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
          and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
    T = np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"]] for p in ps])
    allc = out.get("debug_candidates", [])
    C = np.array([[d["x"] + ox, d["y"] + oy, d["eq"], d["aspect"], d["z"], float(d["weak"]), float(d["interior"]), d["d_mf"]] for d in allc])
    json.dump({"T": T.tolist(), "C": C.tolist(), "F": [[v[0] + ox, v[1] + oy] for v in out["positions_nm"]], "det": det}, open(LAB + "exp11_s%d.json" % seed, "w"))
