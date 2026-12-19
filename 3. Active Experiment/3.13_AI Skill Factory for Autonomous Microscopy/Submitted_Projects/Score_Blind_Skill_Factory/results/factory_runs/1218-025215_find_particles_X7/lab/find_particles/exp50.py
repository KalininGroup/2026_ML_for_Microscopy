import json, math, sys, time, importlib.util
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SK = "results/factory_runs/1218-025215_find_particles_X7/loop3/find_particles/try2/skill.py"
seed = int(sys.argv[1])
spec = importlib.util.spec_from_file_location("sk2", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    t0 = time.time()
    out = mod.run(m, debug=True, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, out)
    print("seed", seed, params, "ok", ok, det, "%.1f s" % dt)
    keep = ["n_tiles", "n_images", "magnification", "image_rotation_deg", "needle_size_scatter",
            "needle_scatter_objects", "needle_window_nm", "n_candidates", "n_found", "error", "unregistered_tiles"]
    print({k: out.get(k) for k in keep})
    # duplicates among returned positions (ground truth, analysis only)
    ox, oy = truth.get("offset_nm", (0.0, 0.0))
    cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = [p for p in sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
          if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
          and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
    used, res = set(), []
    for x, y in out["positions_nm"]:
        x += ox; y += oy
        st = "fp"
        for i, p in enumerate(ps):
            if math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                if i in used:
                    st = "dup"
                else:
                    used.add(i); st = "tp"
                break
        res.append(st)
    print({s: res.count(s) for s in set(res)})
