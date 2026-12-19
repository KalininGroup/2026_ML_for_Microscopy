"""One-seed check of the loop-2 try1 skill (rim mask, weak peaks dropped)."""
import sys, importlib.util, json, time
from factory.twin import twin, bench
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_l2t1", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 390
slot = int(sys.argv[2]) if len(sys.argv) > 2 else 27
with twin(slot=slot) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    t0 = time.time()
    out = mod.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, out)
    print("seed", seed, params, "ok", ok, det, "seconds", round(dt, 1))
    print({k: v for k, v in out.items() if k != "positions_nm"})
