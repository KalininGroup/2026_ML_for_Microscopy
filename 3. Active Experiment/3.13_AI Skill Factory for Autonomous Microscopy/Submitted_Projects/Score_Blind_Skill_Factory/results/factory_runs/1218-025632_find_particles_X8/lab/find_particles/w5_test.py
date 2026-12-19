import sys, time, json, importlib.util
from factory.twin import twin, bench

PATH = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop5/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try1", PATH)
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
    chk = sk.check(m, "find_particles", params, truth, res)
    print("seconds %.1f" % dt)
    print("check", json.dumps(chk)[:400])
    for k in ("images", "frame", "px_nm", "mean_counts", "counts_expected", "exposure_s", "objective_aperture_um", "intensity",
              "noise_mad", "objects_all_classes", "n_wanted_class", "n_found", "axes_matrix_P", "stage_scale", "mag_offset_nm", "restore"):
        print(k, res.get(k))
    print("notes", res.get("notes"))
    print("detector", json.dumps(res.get("detector"))[:600])
