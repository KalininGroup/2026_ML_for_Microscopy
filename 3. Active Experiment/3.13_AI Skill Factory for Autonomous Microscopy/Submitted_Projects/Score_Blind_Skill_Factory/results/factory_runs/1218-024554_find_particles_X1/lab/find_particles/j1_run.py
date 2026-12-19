"""j1: run try1 skill on given seeds (slot 11) and print the grader result."""
import sys, time, importlib.util
from factory.twin import twin, bench

path = "results/factory_runs/1218-024554_find_particles_X1/loop4/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("s_try1", path)
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
sk = bench()
seeds = [int(a) for a in sys.argv[1:]]
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        res = s.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print("seed", seed, params, "ok", ok, det, "%.1f s" % dt, "images", res.get("n_images"), "linked", res.get("tiles_linked"),
              "rms_px %.2f" % res.get("registration_rms_px", -1), "detected", res.get("n_detected"), "notes", res.get("notes"), flush=True)
