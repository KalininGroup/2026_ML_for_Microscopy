"""Experiment 1: run the try0 skill with debug=True, compare its candidate list (D, aspect) with ground truth."""
import importlib.util, json, math, sys, pickle
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-051518_find_particles_X17/lab/find_particles/"
SK = "results/factory_runs/1218-051518_find_particles_X17/loop1/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("skill_t0", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

seeds = [int(a) for a in sys.argv[1:]] or [430, 440]
sk = bench()
import mlm3.skills as S
out = {}
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
        ps = S._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        rec = []
        for p in ps:
            s = p["size_nm"]
            rec.append(dict(x=p["x_nm"], y=p["y_nm"], D=p["equivalent_diameter_nm"], a=S._aspect(p), size=s,
                            keys=[k for k in p.keys()]))
        det = np.array(res.get("detections", []))
        out[seed] = dict(params=params, truth=truth, particles=rec, det=det, ox=ox, oy=oy,
                         pos=res["positions_nm"], cov=res.get("coverage"), kinds=res.get("n_kinds"))
        print(seed, params, "ndet", len(det), "pos", len(res["positions_nm"]), "cov", res.get("coverage"))
        print("example particle", ps[0])
        print(sk.metrics(m).get("defocus_nm"))
pickle.dump(out, open(LAB + "exp1_%s.pkl" % "_".join(map(str, seeds)), "wb"))
