"""Experiment 4: run the try2 skill (coverage top-up) with the grader's check on a few seeds."""
import importlib.util, sys, time
from factory.twin import twin, bench

SK = "results/factory_runs/1218-051518_find_particles_X17/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_t2", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seeds = [int(a) for a in sys.argv[1:]]
sk = bench()
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t = time.time()
        res = mod.run(m, **params)
        dt = time.time() - t
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print(seed, params["size_nm"], params["aspect"], "ok", ok,
              {k: (round(v, 3) if isinstance(v, float) else v) for k, v in det.items()}, "t=%.1f" % dt,
              "imgs", res.get("n_images"), "extra", res.get("extra_tiles"),
              "cov %s -> %.3f" % (None if res.get("coverage_of_raster") is None else round(res["coverage_of_raster"], 3),
                                   res.get("coverage", 0)),
              "links", res.get("links"), res.get("error"), res.get("notes"), flush=True)
