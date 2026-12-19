import sys, time, json, pickle, importlib.util
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/"
SKILL = "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [354, 390]
rec = {}
orig_det = mod._detect


def det(a, *args, **kw):
    out = orig_det(a, *args, **kw)
    rec["dets"] = out[0]
    rec["px"] = None
    return out


mod._detect = det
with twin(slot=15) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, d = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, "ok", ok, "%.1fs" % dt, d, flush=True)
        print({k: v for k, v in out.items() if k != "positions_nm"}, flush=True)
        # truth for diagnosis
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        allp = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        pl = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, shape=p["shape"], deq=float(p["equivalent_diameter_nm"]),
                   asp=float(sk._aspect(p))) for p in allp]
        pickle.dump(dict(params=params, truth=truth, particles=pl, out=out, check=d, dets=rec.get("dets")),
                    open(LAB + "t3_seed%d.pkl" % seed, "wb"))
        print("metrics-after", {k: sk.metrics(m)[k] for k in ("defocus_nm",)}, flush=True)
