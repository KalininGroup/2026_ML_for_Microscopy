import importlib.util, sys, time
from factory.twin import twin, bench

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
spec = importlib.util.spec_from_file_location("skill_try2", ROOT + "loop3/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [65]
with twin(slot=33) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, "ok", ok, "%.1f s" % dt, det)
        print({k: v for k, v in out.items() if k in ("detector", "error", "n_returned", "n_detected_deep", "returned_eqd_aspect_median",
                                                      "returned_eqd_hist", "box_covered_fraction", "n_images", "weak_link")})
