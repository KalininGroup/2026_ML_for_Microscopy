import sys, os, json, importlib.util
sys.path.insert(0, os.getcwd())
from factory.twin import twin, bench

R = "results/factory_runs/1218-024634_find_particles_X3/"
spec = importlib.util.spec_from_file_location("t1", R + "loop3/find_particles/try1/skill.py")
t1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t1)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = t1.run(m, **params)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print("seed", seed, params, ok, det, "sec %.1f" % res.get("seconds", -1), res.get("detector"), "images", res.get("n_images"),
              "cov %.3f" % res.get("coverage", -1), res.get("notes"), flush=True)
