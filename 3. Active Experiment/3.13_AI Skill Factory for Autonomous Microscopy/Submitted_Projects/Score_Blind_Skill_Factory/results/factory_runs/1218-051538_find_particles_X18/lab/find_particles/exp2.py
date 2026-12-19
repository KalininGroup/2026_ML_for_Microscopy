"""Experiment 2: run try1 skill with debug on some seeds; save tiles + geometry + truth to a pickle for offline tests."""
import importlib.util
import math
import pickle
import sys

import numpy as np

from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-051538_find_particles_X18/lab/find_particles/"
SKILL = "<repo>/results/factory_runs/1218-051538_find_particles_X18/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_try1", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

cap = {}
orig = mod._analyse


def wrap(tiles, geo, px, n, x0, y0, size_nm, aspect, cov, debug=False):
    cap["geo"] = geo
    cap["n"] = n
    return orig(tiles, geo, px, n, x0, y0, size_nm, aspect, cov, debug)


mod._analyse = wrap

seeds = [int(s) for s in sys.argv[1:]]
sk = bench()
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=True, **params)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        tp = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, D=float(p["equivalent_diameter_nm"]), a=float(sk._aspect(p)),
                   shape=p["shape"], size=dict((k, float(v)) for k, v in p["size_nm"].items())) for p in allp]
        print("SEED", seed, params, ok, det, "offset", (round(ox, 1), round(oy, 1)), "imgs", res.get("n_images"),
              "cov", res.get("coverage"), "sec", round(res.get("seconds", 0), 1), flush=True)
        out = dict(seed=seed, params=params, check=det, offset=(ox, oy), truth=tp, res={k: v for k, v in res.items() if k != "tiles"},
                   tiles=[(t[0], t[1]) for t in res["tiles"]], geo=cap["geo"], n=cap["n"], px=res["px"], x0y0=res["x0y0"])
        pickle.dump(out, open(LAB + "seed%d.pkl" % seed, "wb"))
        # quick per-class breakdown in the skill frame (truth shifted by -offset)
        want = [p for p in tp if params["size_nm"][0] <= p["D"] <= params["size_nm"][1] and params["aspect"][0] <= p["a"] <= params["aspect"][1]]
        dets = np.array(res["detections"])
        near = 0
        for p in want:
            d = np.hypot(dets[:, 0] - p["x"], dets[:, 1] - p["y"])
            near += int(d.min() <= 0.5 * p["D"] + 5)
        print("   wanted", len(want), "wanted with any detection within tol:", near, flush=True)
