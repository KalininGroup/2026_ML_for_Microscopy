"""Live sanity run of loop4/try2/skill.py on one seed with the grader's check (development only)."""
import importlib.util, json, sys, time
from factory.twin import twin, bench

BASE = "<repo>/results/factory_runs/1218-025632_find_particles_X8/"
spec = importlib.util.spec_from_file_location("skill_t2", BASE + "loop4/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
sk = bench()
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    d0 = sk.metrics(m)["defocus_nm"]
    t0 = time.time()
    res = mod.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, res)
    print("seed", seed, params, "seconds %.1f" % dt, "images", res.get("images"))
    print("check", ok, det)
    print("defocus before/after", d0, sk.metrics(m)["defocus_nm"])
    print("restore", res.get("restore"))
    print("cut_counts", res.get("detector", {}).get("cut_counts"))
    print("notes", res.get("notes"))
