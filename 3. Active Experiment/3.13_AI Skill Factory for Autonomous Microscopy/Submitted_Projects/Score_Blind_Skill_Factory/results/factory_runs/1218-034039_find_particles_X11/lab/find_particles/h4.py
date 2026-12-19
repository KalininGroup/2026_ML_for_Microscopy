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
rec = []
orig = skill._grab
def grab(m, n, t):
    a, px = orig(m, n, t)
    rec.append((n, t, a.astype(np.float32), px))
    return a, px
skill._grab = grab
with twin(slot=31) as port:
    m = sk.connect(port)
    for seed in seeds:
        rec.clear()
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = skill.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, "ok", ok, det, "%.1f s" % dt, "images", out.get("n_images"), "error", out.get("error"), flush=True)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        tc = (cx + ox, cy + oy)
        ps = sk._particles("MgO_Au_ZnO_powder", tc[0] - 3200, tc[1] - 3200, tc[0] + 3200, tc[1] + 3200)
        tp = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, d=p["equivalent_diameter_nm"], asp=sk._aspect(p), shape=p["shape"]) for p in ps]
        big = [r for r in rec if r[0] == 1024]
        np.savez_compressed(LAB + "h4_seed%d.npz" % seed, truth=json.dumps(tp), out=json.dumps(out, default=float), params=json.dumps(params),
                            centre=np.array(truth["centre_nm"]), offset=np.array(truth["offset_nm"]),
                            tiles=np.array([r[2] for r in big]), px=np.array([r[3] for r in big]))
