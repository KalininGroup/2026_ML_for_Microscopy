"""Experiment 2: run try0 once per seed and dump the flattened tiles + truth so detector variants can be tested offline."""
import importlib.util
import json
import sys
import numpy as np

from factory.twin import twin, bench

SKILL = "<repo>/results/factory_runs/1218-044638_find_particles_X14/loop1/find_particles/try0/skill.py"
OUT = "<repo>/results/factory_runs/1218-044638_find_particles_X14/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk0", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
seeds = [int(a) for a in sys.argv[1:]]
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        tr = [dict(x=float(p["x_nm"] - ox), y=float(p["y_nm"] - oy), D=float(p["equivalent_diameter_nm"]),
                   a=float(sk._aspect(p)), shape=str(p["shape"])) for p in allp]
        ij = np.array([t[0] for t in res["tiles"]])
        arr = np.stack([t[1] for t in res["tiles"]])
        np.savez_compressed(OUT + "tiles_seed%d.npz" % seed, ij=ij, tiles=arr)
        json.dump(dict(params=params, truth=tr, px=float(res["px"]), x0y0=[float(res["x0y0"][0]), float(res["x0y0"][1])],
                       returned=len(res["positions_nm"]), check=sk.check(m, "find_particles", params, truth, res)[1]),
                  open(OUT + "meta_seed%d.json" % seed, "w"), default=float)
        print(seed, params, "saved", arr.shape, res["n_images"], res["seconds"])
