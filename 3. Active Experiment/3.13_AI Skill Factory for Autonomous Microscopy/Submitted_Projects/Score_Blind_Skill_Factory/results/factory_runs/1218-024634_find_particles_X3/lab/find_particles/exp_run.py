import sys, json, time, importlib.util
import numpy as np
from factory.twin import twin, bench

SK = "results/factory_runs/1218-024634_find_particles_X3/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("t2", SK)
t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        before = sk.metrics(m)
        t0 = time.time()
        res = t2.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, res)
        after = sk.metrics(m)
        print("seed", seed, params, "ok", ok, det, "%.1f s" % dt)
        print("   true df start %.0f nm -> focus found at readback %s um (expected %.2f) | after df %.1f | imgs %d | exposure %s | notes %s" % (
            before["defocus_nm"], res.get("focus_offset_um"), -before["defocus_nm"] / 1000.0, after["defocus_nm"], res.get("n_images"), res.get("exposure_s"), res.get("notes")))
        print("   kinds", res.get("n_kinds"), "ndet", res.get("n_detected"), "links", res.get("links"), "px", res.get("pixel_nm"), "contrast", res.get("focus_contrast"))
