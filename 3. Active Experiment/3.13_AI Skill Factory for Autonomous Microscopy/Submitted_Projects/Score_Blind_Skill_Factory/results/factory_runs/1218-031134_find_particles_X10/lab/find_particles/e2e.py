import importlib.util, json, sys, time
from factory.twin import twin, bench

SK = "results/factory_runs/1218-031134_find_particles_X10/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_t1", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=33) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        log = {k: v for k, v in out.items() if k not in ("positions_nm", "steps", "tile_offsets_px")}
        print("SEED", seed, params, "ok", ok, "sec", round(dt, 1), det)
        print("  log", json.dumps(log, default=float)[:1500])
