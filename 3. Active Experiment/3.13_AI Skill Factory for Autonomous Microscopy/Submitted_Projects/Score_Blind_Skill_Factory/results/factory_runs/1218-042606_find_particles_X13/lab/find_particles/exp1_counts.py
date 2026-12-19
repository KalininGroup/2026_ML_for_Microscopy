"""Experiment 1: does a higher exposure (TARGET_COUNTS) raise F1 on the thin-margin seeds of try0?"""
import importlib.util
import json
import sys
import time

sys.path.insert(0, "<repo>")
from factory.twin import twin, bench

SK = "<repo>/results/factory_runs/1218-042606_find_particles_X13/loop1/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("sk0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

bk = bench()
seeds = [int(a) for a in sys.argv[1].split(",")]
counts = [float(a) for a in sys.argv[2].split(",")]
with twin(slot=17) as port:
    for seed in seeds:
        for tc in counts:
            mod.TARGET_COUNTS = tc
            m = bk.connect(port)
            params, truth = bk.prepare(m, "find_particles", seed)
            t0 = time.time()
            res = mod.run(m, **params)
            dt = time.time() - t0
            ok, det = bk.check(m, "find_particles", params, truth, res)
            print(json.dumps({"seed": seed, "tc": tc, "params": params, "ok": bool(ok), "det": det,
                              "sec": round(dt, 1), "n_img": res.get("n_images"), "cov": res.get("coverage"),
                              "f0": res.get("focus_offset_um"), "exp": res.get("exposure_s")}), flush=True)
