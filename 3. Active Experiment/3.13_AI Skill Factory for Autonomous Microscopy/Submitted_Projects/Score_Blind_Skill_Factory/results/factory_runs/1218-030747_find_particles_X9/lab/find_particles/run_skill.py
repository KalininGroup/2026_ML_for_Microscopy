import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench

SK = "results/factory_runs/1218-030747_find_particles_X9/loop3/find_particles/try1/skill.py"
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
seed = int(sys.argv[1])
spec = importlib.util.spec_from_file_location("cand", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
with twin(slot=25) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params)
    t0 = time.time()
    out = mod.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, out)
    print("seed", seed, "ok", ok, "seconds", round(dt, 1), det)
    lg = out.get("log", {})
    keep = {k: v for k, v in lg.items() if k not in ("tile_centres_rel_nm",)}
    print(out.get("status"))
    print(json.dumps(keep, default=float)[:2500])
    json.dump({"det": det, "log": lg, "status": out.get("status")}, open(LAB + "run_s%d.json" % seed, "w"), default=float)
