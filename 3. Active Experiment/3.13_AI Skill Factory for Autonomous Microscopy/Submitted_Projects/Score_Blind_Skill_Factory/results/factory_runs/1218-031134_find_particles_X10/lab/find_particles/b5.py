import sys, time, importlib.util, json
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench
SK = "<repo>/results/factory_runs/1218-031134_find_particles_X10/loop4/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk2", SK)
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
sk = bench()
seeds = [int(a) for a in sys.argv[1:]]
with twin(slot=33) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = S.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        keep = {k: out.get(k) for k in ("error", "restore_error", "detector", "closing_nm", "upper_window_factor", "n_detected_deep",
                                       "n_ragged_rejected", "n_returned", "returned_eqd_hist", "defocus_restore_residual_nm",
                                       "box_covered_fraction", "n_images", "focus_set_dz_nm")}
        print("seed", seed, params, "ok", ok, "%.1fs" % dt, det, flush=True)
        print("   ", json.dumps(keep, default=float), flush=True)
        print("    defocus after:", sk.metrics(m)["defocus_nm"], flush=True)
