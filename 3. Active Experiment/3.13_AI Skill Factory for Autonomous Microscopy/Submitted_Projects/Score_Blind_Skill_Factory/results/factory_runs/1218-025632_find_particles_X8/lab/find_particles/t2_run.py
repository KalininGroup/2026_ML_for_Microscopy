import importlib.util, json, sys, time
from factory.twin import twin, bench

SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_try2", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1])
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    t0 = time.time()
    out = mod.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, out)
    print("seed", seed, "ok", ok, "sec %.1f" % dt, det, params)
    print({k: v for k, v in out.items() if k not in ("positions_nm", "diameters_nm", "aspects")})
    print("after metrics defocus", sk.metrics(m)["defocus_nm"])
