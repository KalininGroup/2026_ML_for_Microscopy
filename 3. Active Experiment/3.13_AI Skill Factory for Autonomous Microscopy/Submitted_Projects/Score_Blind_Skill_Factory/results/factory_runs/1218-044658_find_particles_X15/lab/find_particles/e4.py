"""twin check of the try2 skill on a few seeds (278 / 207: 40-120 nm rods, 226: 10-30 nm rods)"""
import importlib.util, sys, time
from factory.twin import twin, bench

SK = "<repo>/results/factory_runs/1218-044658_find_particles_X15/loop3/find_particles/try2/skill.py"
tol = None
seeds = []
for a in sys.argv[1:]:
    if a.startswith("tol="):
        tol = float(a[4:])
    else:
        seeds.append(int(a))
seeds = seeds or [278, 207, 226]
spec = importlib.util.spec_from_file_location("skill_try2", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if tol is not None:
    mod.ROD_LOW_TOL = tol
sk = bench()
with twin(slot=23) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        res = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print(seed, params, ok, det, "%.1fs" % dt, "images", res.get("n_images"), "cov %.3f" % res.get("coverage", -1),
              "rescue", res.get("tilt_rescue"), "notes", res.get("notes"), flush=True)
