"""m9: end-to-end run of try1 on given seeds (one twin session)."""
import importlib.util, json, sys, time
from factory.twin import twin, bench

SK = "results/factory_runs/1218-024715_find_particles_X5/loop3/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=21) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        before = sk.metrics(m)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        after = sk.metrics(m)
        info = {k: out.get(k) for k in ("n_found", "n_images", "n_found_before_dedupe", "counts", "tiles_not_registered",
                                         "coverage_fraction", "orientation_source", "profile_scale_vs_footprint",
                                         "profile_calibration_needles", "error")}
        print("seed", seed, params, "ok", ok, round(dt, 1), "s", det)
        print(json.dumps(info, default=float))
        print("defocus before/after", before["defocus_nm"], after["defocus_nm"])
