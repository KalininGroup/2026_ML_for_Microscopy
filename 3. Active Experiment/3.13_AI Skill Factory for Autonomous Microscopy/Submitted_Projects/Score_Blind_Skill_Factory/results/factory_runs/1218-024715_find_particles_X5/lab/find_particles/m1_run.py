"""m1: run the loop3/try0 skill with debug=True on seed 401 (+ one more large-rod seed), save blobs + truth."""
import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop3/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=21) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3500, cy - 3500, cx + 3500, cy + 3500)
        gt = []
        for p in ps:
            gt.append({"x": p["x_nm"] - ox, "y": p["y_nm"] - oy, "d": p["equivalent_diameter_nm"], "asp": sk._aspect(p),
                       "size": p["size_nm"], "kind": str(p.get("kind", p.get("type", p.get("material", "")))),
                       "raw": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in p.items() if k != "size_nm"}})
        info = {k: v for k, v in out.items() if k not in ("debug_blobs",)}
        json.dump({"params": params, "check": det, "ok": ok, "secs": dt, "gt": gt, "out": info, "blobs": out.get("debug_blobs", []),
                   "centre": [cx, cy], "start": truth["centre_nm"]}, open(LAB + f"m1_{seed}.json", "w"), default=float)
        print("seed", seed, params, "ok", ok, round(dt, 1), det, "ngt", len(gt), "nblobs", len(out.get("debug_blobs", [])))
        print(gt[0])
