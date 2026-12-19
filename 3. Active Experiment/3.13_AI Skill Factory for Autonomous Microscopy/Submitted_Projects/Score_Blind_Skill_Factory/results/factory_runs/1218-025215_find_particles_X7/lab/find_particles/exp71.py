"""End-to-end run of loop4 try2 on seeds given in argv (one twin session). usage: exp71.py seed [seed ...]"""
import sys, importlib.util, json, time
from factory.twin import twin, bench
B = "results/factory_runs/1218-025215_find_particles_X7/"
spec = importlib.util.spec_from_file_location("sk_t2", B + "loop4/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
for seed in [int(a) for a in sys.argv[1:]]:
    with twin(slot=27) as port:
        m = sk.connect(port)
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print(seed, params, ok, det, "%.1fs" % dt)
        print({k: out.get(k) for k in ("n_images", "n_raw_peaks", "n_candidates", "rim_applied", "n_rim_dropped",
                                        "rim_mask_fraction", "needle_window_nm", "unregistered_tiles", "error", "rim_error")})
        sys.stdout.flush()
