"""Experiment 3: does a higher dose (TARGET_COUNTS) change F1 of the try1 skill? Same seeds, two doses."""
import importlib.util, sys, time
from factory.twin import twin, bench

SK = "results/factory_runs/1218-051518_find_particles_X17/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_t1", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seeds = [int(a) for a in sys.argv[1:]]
sk = bench()
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        for dose in (20000.0, 80000.0):
            mod.TARGET_COUNTS = dose
            params, truth = sk.prepare(m, "find_particles", seed)
            t = time.time()
            res = mod.run(m, **params)
            dt = time.time() - t
            ok, det = sk.check(m, "find_particles", params, truth, res)
            print(seed, "dose", dose, "ok", ok, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in det.items()},
                  "t=%.1f" % dt, "imgs", res.get("n_images"), "cov %.3f" % res.get("coverage", 0), flush=True)
