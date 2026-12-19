"""exp5: run try2 end to end with the grader's check; report true defocus before / after."""
import sys, time, importlib.util
sys.path.insert(0, "external/repo")
from factory.twin import twin, bench

spec = importlib.util.spec_from_file_location("t2", "results/factory_runs/1218-024655_find_particles_X4/loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1].split(",")]
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        mt0 = sk.metrics(m)
        t1 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t1
        mt1 = sk.metrics(m)
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, ok, "%.1fs" % dt, det, "images", out.get("n_images"), "ndet", out.get("n_detected"),
              "before-merge", out.get("n_found_before_merge"), "defocus %.2f -> %.2f" % (mt0["defocus_nm"], mt1["defocus_nm"]), out.get("notes"))
