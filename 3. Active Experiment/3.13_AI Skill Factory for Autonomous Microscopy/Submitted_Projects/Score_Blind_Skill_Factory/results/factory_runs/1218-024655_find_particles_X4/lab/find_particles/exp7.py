"""exp7: run try3 end to end with the grader's check."""
import sys, time, importlib.util
sys.path.insert(0, "external/repo")
from factory.twin import twin, bench

spec = importlib.util.spec_from_file_location("t3", "results/factory_runs/1218-024655_find_particles_X4/loop1/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1].split(",")]
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t1 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t1
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, ok, "%.1fs" % dt, det, "images", out.get("n_images"), "ndet", out.get("n_detected"),
              "cut", out.get("n_blobs_cut_at_neck"), out.get("notes"))
