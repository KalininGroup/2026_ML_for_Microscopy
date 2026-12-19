import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [89]
with twin(slot=21) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        info = {k: v for k, v in out.items() if k != "positions_nm"}
        print("seed", seed, params, "ok", ok, round(dt, 1), "s", det)
        print(json.dumps(info, default=float)[:1800])
        json.dump({"out": out, "truth": truth, "params": params}, open(LAB + f"out_{seed}.json", "w"), default=float)
