"""k1: run loop5 try1 skill (debug) on seeds; save raw tiles + detections + full truth dicts for offline analysis."""
import sys, importlib.util, time, pickle
import numpy as np
sys.path.insert(0, "external/repo")
from factory.twin import twin, bench
from mlm3 import skills as S

LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t1", "results/factory_runs/1218-024655_find_particles_X4/loop5/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1].split(",")]
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        ps = S._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        t0 = time.time()
        out = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, ok, "%.1fs" % dt, det, "images", out.get("n_images"), flush=True)
        pickle.dump(dict(seed=seed, params=params, offset=(ox, oy), truth=ps, tiles=out["tiles"], px=out["px"], x0y0=out["x0y0"],
                         dets=out["detections"],
                         res={k: v for k, v in out.items() if k not in ("tiles", "detections")}), open(LAB + "k1_seed%d.pkl" % seed, "wb"))
