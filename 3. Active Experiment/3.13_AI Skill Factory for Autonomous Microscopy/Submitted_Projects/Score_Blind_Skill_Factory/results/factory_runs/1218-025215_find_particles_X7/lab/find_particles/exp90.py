"""Run try3 skill end to end on one seed. usage: exp90.py seed"""
import sys, importlib.util, json, time
from factory.twin import twin, bench
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop4/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("sk_t3", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1])
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    t0 = time.time()
    out = mod.run(m, **params)
    ok, det = sk.check(m, "find_particles", params, truth, out)
    print(seed, params, ok, det, "seconds %.1f" % (time.time() - t0))
    keep = ["error", "n_images", "n_candidates", "n_found", "needle_size_scatter", "needle_window_nm", "n_rejected_single_view",
            "n_rim_dropped", "unregistered_tiles", "image_rotation_deg", "magnification", "restored"]
    print({k: out.get(k) for k in keep})
