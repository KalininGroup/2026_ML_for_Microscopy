import importlib.util, json, sys, time
from factory.twin import twin, bench

SK = "results/factory_runs/1218-024715_find_particles_X5/loop1/find_particles/try2/skill.py"
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1])
with twin(slot=21) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    before = sk.metrics(m)
    t0 = time.time()
    out = mod.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, out)
    after = sk.metrics(m)
    print("seed", seed, params, "ok", ok, "seconds", round(dt, 1), det)
    print("defocus before/after", before["defocus_nm"], after["defocus_nm"])
    print({k: v for k, v in out.items() if k not in ("positions_nm", "tile_shifts_px")})
    print("shifts", out.get("tile_shifts_px"))
    json.dump({"out": out, "det": det}, open(LAB + f"e6_{seed}.json", "w"), default=float)
