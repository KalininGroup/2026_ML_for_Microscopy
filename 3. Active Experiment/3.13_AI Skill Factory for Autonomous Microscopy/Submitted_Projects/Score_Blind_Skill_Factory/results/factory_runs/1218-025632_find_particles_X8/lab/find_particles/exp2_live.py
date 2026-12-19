"""Live check of try1 skill on the twin (slot 37): does it run, restore and report; score with the grader."""
import importlib.util
import sys
import time
from factory.twin import twin, bench

SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop3/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("t1", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seeds = [int(s) for s in sys.argv[1:]] or [126]
sk = bench()
with twin(slot=37) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        mag0, int0 = m.optics.magnification.value.nominal, m.optics.intensity
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print(seed, params, "ok", ok, det, "sec %.1f" % dt, flush=True)
        print("  restore:", out.get("restore"), " mag back:", m.optics.magnification.value.nominal, "was", mag0,
              " int", m.optics.intensity, "was", int0, flush=True)
        print("  notes:", out.get("notes"), flush=True)
