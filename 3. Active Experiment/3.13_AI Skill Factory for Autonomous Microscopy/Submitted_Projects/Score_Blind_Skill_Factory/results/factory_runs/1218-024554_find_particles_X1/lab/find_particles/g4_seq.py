"""g4: run try0 on seeds in sequence in ONE twin session (like the loop does) and log the tile registrations."""
import sys, json, math, pickle, importlib.util
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s0", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try0/skill.py")
s0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s0)
orig = s0._shift
LOG = []
def logged(a, b):
    r = orig(a, b)
    LOG.append((r[0].tolist(), float(r[1]), float(r[2])))
    return r
s0._shift = logged
sk = bench()
seeds = [int(a) for a in sys.argv[1:]]
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        del LOG[:]
        res = s0.run(m, debug=True, **params)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print("seed", seed, params, ok, det, "n_det", res["n_detected"], "rot", res["image_to_stage"][0], "links", res["links"])
        for l in LOG:
            print("   shift (row,col px) %8.1f %8.1f  peak %6.1f ncc %.2f" % (l[0][0], l[0][1], l[1], l[2]))
        pickle.dump(dict(log=list(LOG), res={k: v for k, v in res.items() if k != "tiles"}, params=params, check=det), open(LAB + "g4_%d.pkl" % seed, "wb"))
