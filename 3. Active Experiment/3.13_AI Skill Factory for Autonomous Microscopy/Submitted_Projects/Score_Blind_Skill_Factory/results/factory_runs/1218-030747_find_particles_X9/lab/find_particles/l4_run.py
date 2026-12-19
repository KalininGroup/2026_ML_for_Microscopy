"""Run the loop3/try1 skill on one seed, store every tile image + the true particles + the skill's tile centres.
usage: l4_run.py <seed>   (slot 25)."""
import importlib.util, json, math, sys, time, pickle
import numpy as np
from factory.twin import twin, bench

SK = "results/factory_runs/1218-030747_find_particles_X9/loop3/find_particles/try1/skill.py"
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
seed = int(sys.argv[1])
spec = importlib.util.spec_from_file_location("cand", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
IMGS = []
_orig = mod._grab


def _spy(m_, size, exposure):
    d, px = _orig(m_, size, exposure)
    if size >= 1024:
        IMGS.append((d.astype(np.float32), px))
    return d, px


mod._grab = _spy
with twin(slot=25) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params)
    t0 = time.time()
    out = mod.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, out)
    print("seed", seed, "ok", ok, "seconds", round(dt, 1), det)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    allp = sk._particles("MgO_Au_ZnO_powder", cx - 3500, cy - 3500, cx + 3500, cy + 3500)
    P = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, d=p["equivalent_diameter_nm"], asp=sk._aspect(p), shape=p["shape"],
              size=p["size_nm"], raw={k: v for k, v in p.items() if k not in ("size_nm",)}) for p in allp]
    pickle.dump({"params": params, "truth": truth, "out": out, "imgs": IMGS, "P": P, "det": det},
                open(LAB + "l4_seed%d.pkl" % seed, "wb"))
    print(len(P), "particles; example", allp[0])
    lg = out["log"]
    print(out["status"], {k: v for k, v in lg.items() if k not in ("tile_centres_rel_nm", "restored")})
