"""Loop4 try2 skill: run on given seeds (slot 19), print F1, halo, state restore; save detections for offline analysis."""
import importlib.util
import json
import pickle
import sys
import time

from factory.twin import twin, bench

R = "results/factory_runs/1218-024655_find_particles_X4/"
spec = importlib.util.spec_from_file_location("t2", R + "loop4/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seeds = [int(a) for a in sys.argv[1].split(",")]
sk = bench()
dump = {}
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        before = sk.metrics(m)
        t0 = time.time()
        out = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        after = sk.metrics(m)
        print(seed, params, ok, round(dt, 1), det, flush=True)
        print("  defocus before/after", before["defocus_nm"], after["defocus_nm"], "notes", out.get("notes"),
              "images", out.get("n_images"), "ndet", out.get("n_detected"), "ret", out.get("n_returned"), flush=True)
        print("  halo", out.get("halo_measured"), out.get("halo_k_nm_per_um"), out.get("halo_nm_on_diameter"),
              out.get("halo_pairs"), "eqd_hist", out.get("eqd_hist_nm_0_10_20_30_40_60_80_120_inf"),
              "long", out.get("n_rejected_too_long"), flush=True)
        try:
            tr = sk.metrics(m)
        except Exception:
            tr = None
        dump[seed] = dict(params=params, det=det, dets=out.get("detections"), pos=out.get("positions_nm"),
                          x0y0=out.get("x0y0"))
        try:
            dump[seed]["truth"] = truth
        except Exception:
            pass
pickle.dump(dump, open(R + "lab/find_particles/w1.pkl", "wb"))
