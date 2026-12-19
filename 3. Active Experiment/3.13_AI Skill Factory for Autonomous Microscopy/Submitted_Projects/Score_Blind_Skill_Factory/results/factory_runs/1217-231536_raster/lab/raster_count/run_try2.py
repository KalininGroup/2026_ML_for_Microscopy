import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench

sk = bench()
SKILL = "<repo>/results/factory_runs/1217-231536_raster/round1/raster_count/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "raster_count", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "raster_count", params, truth, out)
        n_true = det["true"]
        print("seed", seed, "ok", ok, "%.1fs" % dt, det, "px", out.get("px_nm"), "err", out.get("error"), flush=True)
        print("  tiles", out.get("tiles"), flush=True)
        for k in sorted((out.get("dark") or {})):
            print("  k=%.1f dark %d bright %d  dark-bright %d  (true %d)  ratio dark %.2f  d-b %.2f" % (k, out["dark"][k], out["bright"][k], out["dark"][k] - out["bright"][k], n_true,
                  out["dark"][k] / n_true, (out["dark"][k] - out["bright"][k]) / n_true), flush=True)
