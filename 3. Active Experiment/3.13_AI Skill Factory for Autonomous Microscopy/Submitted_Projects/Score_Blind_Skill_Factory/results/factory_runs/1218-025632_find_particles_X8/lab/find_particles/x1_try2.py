"""Live run of loop5/try2/skill.py on one seed with the grader's check (development only)."""
import sys, time, json, importlib.util
from factory.twin import twin, bench

PATH = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop5/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_try2", PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1])
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params)
    t0 = time.time()
    res = mod.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, res)
    print("seconds %.1f" % dt, "ok", ok, "check", det)
    for k in ("images", "frame", "px_nm", "mean_counts", "noise_mad", "objects_all_classes", "n_wanted_class", "n_found",
              "axes_matrix_P", "mag_offset_nm", "restore"):
        print(k, res.get(k))
    print("detector", json.dumps(res.get("detector"))[:500])
