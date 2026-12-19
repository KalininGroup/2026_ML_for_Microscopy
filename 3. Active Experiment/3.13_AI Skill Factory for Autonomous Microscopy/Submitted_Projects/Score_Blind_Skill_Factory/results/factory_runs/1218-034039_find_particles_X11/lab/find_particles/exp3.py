"""Exp 3: run the try2 skill on one or more seeds and grade it with the ground truth (development only)."""
import json
import sys
import time
import importlib.util
import numpy as np

sys.path.insert(0, "<repo>")
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk2", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop2/find_particles/try2/skill.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [283]
with twin(slot=31) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        before = sk.metrics(m)
        t = time.time()
        res = S.run(m, **params)
        dt = time.time() - t
        ok, det = sk.check(m, "find_particles", params, truth, res)
        after = sk.metrics(m)
        print("=== seed", seed, "params", params, "ok", ok, det, "seconds %.1f" % dt)
        show = {k: v for k, v in res.items() if k not in ("positions_nm", "log", "selected_d_asp_z")}
        for k, v in show.items():
            print("  ", k, v)
        print("   log", res.get("log"))
        print("   truth before/after defocus", before["defocus_nm"], after["defocus_nm"], "mag restored?", m.optics.magnification.value.nominal,
              "I", m.optics.intensity)
        json.dump(res, open(LAB + "exp3_seed%d.json" % seed, "w"))
