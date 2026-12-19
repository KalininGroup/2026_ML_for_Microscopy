import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try1", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
store = {}
orig = mod._detect


def wrapped(a, px, *args, **kw):
    store["a"], store["px"] = a, px
    return orig(a, px, *args, **kw)


mod._detect = wrapped
seeds = [int(s) for s in sys.argv[1].split(",")]
with twin(slot=37) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        info = {k: v for k, v in out.items() if k not in ("positions_nm", "diameters_nm", "aspects")}
        print("seed", seed, params, "ok", ok, "%.1f s" % dt, det)
        print("   info", json.dumps(info, default=float)[:1800])
        np.save(LAB + "t4run_%d.npy" % seed, store["a"].astype(np.float32))
        d = out.get("diameters_nm", [])
        if d:
            print("   diam hist", np.histogram(d, bins=8)[0].tolist(), "min/max", min(d), max(d))
