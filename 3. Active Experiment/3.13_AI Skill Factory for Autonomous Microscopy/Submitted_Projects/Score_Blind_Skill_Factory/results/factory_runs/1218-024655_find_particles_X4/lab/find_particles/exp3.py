"""exp3: run the try3 skill end to end on a few development seeds and score with the grader."""
import sys, json, time, importlib.util
from factory.twin import twin, bench

spec = importlib.util.spec_from_file_location(
    "sk3", "<repo>/results/factory_runs/1218-024655_find_particles_X4/loop3/find_particles/try3/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
seeds = [int(a) for a in sys.argv[1:]] or [86, 329]
sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = S.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        keys = ["n_detected", "n_returned", "halo_measured", "halo_k_nm_per_um", "halo_offset_nm", "halo_pairs", "halo_diff_nm",
                "n_images", "focus_found_um", "notes", "restored", "eqd_hist_nm_0_10_20_30_40_60_80_120_inf"]
        print("seed", seed, params, "OK" if ok else "FAIL", "%.1fs" % dt, det)
        print("   ", {k: out.get(k) for k in keys})
