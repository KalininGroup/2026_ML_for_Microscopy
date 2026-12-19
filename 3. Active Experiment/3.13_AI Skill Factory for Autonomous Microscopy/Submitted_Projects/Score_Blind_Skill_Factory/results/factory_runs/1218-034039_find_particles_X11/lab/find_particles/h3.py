import importlib.util, json, sys, time, math
import numpy as np
from factory.twin import twin, bench

BASE = "results/factory_runs/1218-034039_find_particles_X11/"
LAB = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try3/skill.py")
skill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skill)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [2]
with twin(slot=31) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        d_start = sk.metrics(m)["defocus_nm"]
        t0 = time.time()
        out = skill.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, "start truth defocus %.0f" % d_start, "end truth defocus %.0f" % sk.metrics(m)["defocus_nm"], "ok", ok, det, "%.1f s" % dt, "images", out.get("n_images"), "error", out.get("error"), flush=True)
        print({k: v for k, v in out.items() if k not in ("positions_nm", "all_detections", "tile_poses_nm")}, flush=True)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        tc = (cx + ox, cy + oy)
        ps = sk._particles("MgO_Au_ZnO_powder", tc[0] - 3200, tc[1] - 3200, tc[0] + 3200, tc[1] + 3200)
        tp = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, d=p["equivalent_diameter_nm"], asp=sk._aspect(p), shape=p["shape"]) for p in ps]
        np.savez_compressed(LAB + "h3_seed%d.npz" % seed, truth=json.dumps(tp), out=json.dumps(out, default=float), params=json.dumps(params), centre=np.array(truth["centre_nm"]), offset=np.array(truth["offset_nm"]))
