import importlib.util, sys, time, json
from factory.twin import twin, bench

SK = "results/factory_runs/1217-231456_c2/round1/center_c2_aperture/try1/skill.py"
seeds = [int(s) for s in sys.argv[1:]] or [7, 31]
spec = importlib.util.spec_from_file_location("sk", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "center_c2_aperture", seed)
        I0 = m.optics.intensity
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "center_c2_aperture", params, truth, out)
        print("seed", seed, "I0=%.3f" % I0, "ok", ok, "%.1fs" % dt, det, json.dumps(out, default=float))
