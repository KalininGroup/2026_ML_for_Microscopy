import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [89]
with twin(slot=21) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        before = sk.metrics(m)
        t0 = time.time()
        out = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        after = sk.metrics(m)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3500, cy - 3500, cx + 3500, cy + 3500)
        gt = [{"x": p["x_nm"] - ox, "y": p["y_nm"] - oy, "d": p["equivalent_diameter_nm"], "asp": sk._aspect(p),
               "kind": str(p.get("kind", p.get("type", p.get("material", "")))), "size": p["size_nm"]} for p in ps]
        info = {k: v for k, v in out.items() if k not in ("positions_nm", "debug_blobs", "tile_shifts_px")}
        print("seed", seed, params, "ok", ok, round(dt, 1), "s", det)
        print(json.dumps(info, default=float)[:2500])
        print("defocus before/after", before["defocus_nm"], after["defocus_nm"])
        json.dump({"out": out, "truth": truth, "params": params, "gt": gt, "det": det},
                  open(LAB + f"h1_{seed}.json", "w"), default=float)
