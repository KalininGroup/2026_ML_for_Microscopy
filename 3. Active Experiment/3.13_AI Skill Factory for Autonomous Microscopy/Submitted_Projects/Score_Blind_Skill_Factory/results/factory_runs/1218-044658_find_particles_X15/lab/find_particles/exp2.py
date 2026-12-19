"""exp2: run the try1 skill (non-debug) on a few seeds and print the check + rescue info."""
import importlib.util
import sys
from factory.twin import twin, bench

SK = "<repo>/results/factory_runs/1218-044658_find_particles_X15/loop3/find_particles/try1/skill.py"
seeds = [int(s) for s in sys.argv[1:]] or [278]
spec = importlib.util.spec_from_file_location("skill_try1", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
with twin(slot=23) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, **params)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print(seed, params, ok, det, "sec %.1f" % res.get("seconds", -1), "imgs", res.get("n_images"),
              "cov %.3f" % res.get("coverage", -1), "tilt", res.get("tilt_rescue"), "notes", res.get("notes"), flush=True)
