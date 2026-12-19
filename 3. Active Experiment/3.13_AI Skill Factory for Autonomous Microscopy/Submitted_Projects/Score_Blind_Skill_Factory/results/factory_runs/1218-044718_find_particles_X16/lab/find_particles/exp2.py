"""Exp 2: save the tiles (flattened images, as the skill sees them) plus ground truth for several seeds, so that
detection variants can be developed offline. Development only."""
import sys, math, json, importlib.util
import numpy as np
from factory.twin import twin, bench

skill_path = sys.argv[1]
outdir = sys.argv[2]
seeds = [int(s) for s in sys.argv[3:]]
sk = bench()
spec = importlib.util.spec_from_file_location("skill_under_test", skill_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

with twin(slot=29) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx += ox; cy += oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        P = np.array([[p["x_nm"], p["y_nm"], float(p["equivalent_diameter_nm"]), float(sk._aspect(p)),
                       {"cube": 0, "sphere": 1, "rod": 2}.get(p["shape"], 3)] for p in allp])
        tiles = res.pop("tiles")
        ij = np.array([t[0] for t in tiles])
        X = np.stack([t[1] for t in tiles])
        np.savez_compressed(outdir + "/seed%d.npz" % seed, X=X, ij=ij, px=res["px"], n=X.shape[1], x0y0=np.array(res["x0y0"]),
                            P=P, off=np.array([ox, oy]), lo=params["size_nm"][0], hi=params["size_nm"][1],
                            a0=params["aspect"][0], a1=params["aspect"][1])
        chk = sk.check(m, "find_particles", params, truth, res)
        print(seed, params, chk, "seconds", res.get("seconds"), flush=True)
