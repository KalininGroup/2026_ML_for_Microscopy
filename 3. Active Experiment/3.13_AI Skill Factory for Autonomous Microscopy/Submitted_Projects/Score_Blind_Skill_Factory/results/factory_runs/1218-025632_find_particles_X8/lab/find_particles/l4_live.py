"""Live run of loop4/try1/skill.py on one seed with the grader's check (development only)."""
import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench

BASE = "<repo>/results/factory_runs/1218-025632_find_particles_X8/"
spec = importlib.util.spec_from_file_location("skill_t1", BASE + "loop4/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
sk = bench()
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    d_before = sk.metrics(m)["defocus_nm"]
    t0 = time.time()
    res = mod.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, res)
    d_after = sk.metrics(m)["defocus_nm"]
    print("seed", seed, "params", params, "seconds %.1f" % dt, "images", res.get("images"))
    print("check", ok, det)
    print("defocus true before/after", d_before, d_after)
    print("scan", json.dumps(res.get("defocus_scan")))
    print("restore", res.get("restore"))
    print("detector", res.get("detector"))
    print("notes", res.get("notes"))
    print("n returned", len(res.get("positions_nm", [])))
