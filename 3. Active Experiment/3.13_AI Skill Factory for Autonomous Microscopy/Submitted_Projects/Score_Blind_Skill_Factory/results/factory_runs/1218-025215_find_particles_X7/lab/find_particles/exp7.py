import sys, importlib.util, json, time
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_try2", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 390
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    t0 = time.time()
    out = mod.run(m, debug=True, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, out)
    dbg = out.pop("debug_candidates", None)
    out.pop("positions_nm", None)
    print("seed", seed, params, "ok", ok, det, "seconds", round(dt, 1))
    print(json.dumps({k: v for k, v in out.items() if k != "noise_sigma"}, default=float)[:2500])
    print("defocus", sk.metrics(m)["defocus_nm"])
