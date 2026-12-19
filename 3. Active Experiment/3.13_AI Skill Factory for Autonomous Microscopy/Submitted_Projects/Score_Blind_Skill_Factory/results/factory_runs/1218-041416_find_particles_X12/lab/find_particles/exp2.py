import sys, json, math, importlib.util, pickle
import numpy as np
from factory.twin import twin, bench

sk = bench()
LAB = "results/factory_runs/1218-041416_find_particles_X12/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk0", "results/factory_runs/1218-041416_find_particles_X12/loop1/find_particles/try0/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=23) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        out = {"params": params, "ox": ox, "oy": oy, "seed": seed,
               "tiles": res["tiles"], "px": res["px"], "x0y0": res["x0y0"], "n": res["tiles"][0][1].shape[0],
               "pos": res.get("positions_nm"), "det": res.get("detections"),
               "truth": [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, D=float(p["equivalent_diameter_nm"]), asp=sk._aspect(p),
                              kind=p.get("shape"), size=p["size_nm"]) for p in allp]}
        pickle.dump(out, open(LAB + "exp2_seed%d.pkl" % seed, "wb"))
        print(seed, params, len(allp), "pos", len(res["positions_nm"]), res["notes"], res["coverage"], flush=True)
