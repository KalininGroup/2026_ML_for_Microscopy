"""Experiment 2: acquire and save the tiles (debug output of the try2 skill) + truth, so detection variants can be
replayed offline without the twin."""
import importlib.util, pickle, sys
import numpy as np
from factory.twin import twin, bench

SK = "results/factory_runs/1218-024655_find_particles_X4/loop6/find_particles/try2/skill.py"
OUT = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try2", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seeds = [int(s) for s in sys.argv[1:]]
sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        pickle.dump(dict(seed=seed, params=params, ox=ox, oy=oy, cx=cx, cy=cy, allp=allp, tiles=res["tiles"], px=res["px"],
                         x0y0=res["x0y0"], x_cal=res["x_cal"], positions=res["positions_nm"],
                         h=res["halo_nm_on_diameter"], under=(res["under_focus_um"],)),
                    open(OUT + "exp2_seed%d.pkl" % seed, "wb"))
        print("saved", seed, len(res["positions_nm"]), res["halo_nm_on_diameter"])
