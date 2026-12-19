"""h1: run loop4 try2 end to end (debug) on seeds; save raw tiles + detections + truth for offline analysis."""
import sys, importlib.util, time, pickle
import numpy as np
sys.path.insert(0, "external/repo")
from factory.twin import twin, bench
from mlm3 import skills as S

LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t2", "results/factory_runs/1218-024655_find_particles_X4/loop4/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1].split(",")]
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        ps = S._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        T = [(p["x_nm"], p["y_nm"], float(p["equivalent_diameter_nm"]), S._aspect(p), p["shape"]) for p in ps]
        t0 = time.time()
        out = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, ok, "%.1fs" % dt, det, "images", out.get("n_images"), "notes", out.get("notes"), flush=True)
        pickle.dump(dict(seed=seed, params=params, offset=(ox, oy), T=T, tiles=out["tiles"], px=out["px"], x0y0=out["x0y0"],
                         dets=out["detections"],
                         res={k: v for k, v in out.items() if k not in ("tiles", "detections")}), open(LAB + "h1_seed%d.pkl" % seed, "wb"))
