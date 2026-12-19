import importlib.util, json, sys, time
from factory.twin import twin, bench

SK = "results/factory_runs/1218-030747_find_particles_X9/loop3/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("cand", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
with twin(slot=25) as port:
    m = sk.connect(port)
    for seed in [int(a) for a in sys.argv[1:]]:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        lg = out["log"]
        print("seed", seed, params, "ok", ok, "%.1fs" % dt, det)
        print("   status", out["status"], "images", lg["images"], "before_rule", lg.get("needles_before_container_rule"),
              "dropped", lg.get("needles_dropped_inside_larger_objects"), "median_deq", lg.get("median_deq_nm"))
