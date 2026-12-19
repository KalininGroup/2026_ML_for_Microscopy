import importlib.util, json, math, sys, time
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
SK = "results/factory_runs/1218-031134_find_particles_X10/loop1/find_particles/try3/skill.py"
seeds = [int(s) for s in sys.argv[1:]] or [270]
spec = importlib.util.spec_from_file_location("skill_try3", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
rec = []
orig = mod._grab


def grab(m, n, t):
    a, p = orig(m, n, t)
    cfg = sk._cfg(m)
    c = json.loads(cfg.get_value("twin.mtruth"))["last"]["centre_nm"]
    rec.append((a.astype(np.float32), p, float(t), c))
    return a, p


mod._grab = grab
with twin(slot=33) as port:
    m = sk.connect(port)
    for seed in seeds:
        rec.clear()
        params, truth = sk.prepare(m, "find_particles", seed)
        out = mod.run(m, **params)
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("SEED", seed, params, ok, det)
        big = [r for r in rec if r[0].shape[0] >= 1024]
        np.savez(LAB + "t3rec_seed%d.npz" % seed, imgs=np.array([r[0] for r in big]), pix=np.array([r[1] for r in big]),
                 centres=np.array([r[3] for r in big]), texp=np.array([r[2] for r in big]),
                 offset=np.array(truth["offset_nm"]), centre=np.array(truth["centre_nm"]))
        print("saved", len(big), [r[0].shape for r in big][:3], [np.round(r[3], 1).tolist() for r in big])
