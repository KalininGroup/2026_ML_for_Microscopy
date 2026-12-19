import json, sys, time, math, importlib.util, pickle
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/"
SKILL = "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try1/skill.py"
seeds = [int(s) for s in sys.argv[1:]] or [12, 1, 22]
sk = bench()

spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

rec = []
orig = mod._grab


def grab(m, n=1024, t=0.5):
    a, px = orig(m, n, t)
    rec.append((n, t, a.astype(np.float32), px))
    return a, px


mod._grab = grab

with twin(slot=15) as port:
    m = sk.connect(port)
    for seed in seeds:
        rec.clear()
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, "ok", ok, "%.1fs" % dt, det)
        print({k: v for k, v in out.items() if k not in ("positions_nm", "_debug", "intensity_scan")})
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        pl = []
        for p in allp:
            pl.append(dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, pop=p["population"], shape=p["shape"], size=p["size_nm"],
                           deq=p["equivalent_diameter_nm"], asp=sk._aspect(p)))
        big = [(n, t) for n, t, a, px in rec if n == 1024]
        np.savez_compressed(LAB + "seed%d_tiles.npz" % seed, tiles=np.stack([a for n, t, a, px in rec if n == 1024]))
        pickle.dump(dict(params=params, truth=truth, particles=pl, out=out, check=det, intensity_scan=out.get("intensity_scan")),
                    open(LAB + "seed%d_info.pkl" % seed, "wb"))
        print("n images", len(rec), "n true in window (all sizes)", len(pl))
