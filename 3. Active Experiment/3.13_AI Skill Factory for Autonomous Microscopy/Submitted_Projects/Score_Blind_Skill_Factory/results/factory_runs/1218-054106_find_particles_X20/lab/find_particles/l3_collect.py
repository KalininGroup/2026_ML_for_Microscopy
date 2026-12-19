"""Loop2 try2 experiment 1: run the loop2 try0 skill (debug=True) on thin seeds; save detections + ground truth
(ground truth is for development only: finding causes)."""
import importlib.util
import pickle
import sys
import time

import numpy as np

from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-054106_find_particles_X20/lab/find_particles/"
SKILL = sys.argv[1]
tag = sys.argv[2]
seeds = [int(s) for s in sys.argv[3:]]

spec = importlib.util.spec_from_file_location("skill_x", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
with twin(slot=29) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        res = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, res)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        tr = []
        for p in allp:
            s = p["size_nm"]
            a = sk._aspect(p)
            tr.append(dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, D=p["equivalent_diameter_nm"], a=a, size=dict(s),
                           shape=p.get("shape", p.get("kind"))))
        tiles = res.pop("tiles", None)
        out = dict(seed=seed, params=params, check=det, seconds=dt, truth=tr,
                   res={k: v for k, v in res.items() if k not in ("detections",)},
                   dets=res.get("detections"), offset=(ox, oy), x0y0=res.get("x0y0"), px=res.get("px"),
                   pos=res.get("positions_nm"))
        pickle.dump(out, open(LAB + "%s_seed%d.pkl" % (tag, seed), "wb"))
        if tiles is not None:
            np.savez_compressed(LAB + "%s_tiles_seed%d.npz" % (tag, seed),
                                **{("t%d_%d_%d" % (k, t[0][0], t[0][1])): t[1] for k, t in enumerate(tiles)})
        print(seed, params, det, round(dt, 1), "cov", round(res.get("coverage", -1), 3), "n_dets",
              len(res.get("detections", [])), flush=True)
