"""Experiment 2: where does the time go in one run (seed 75)? cProfile of the try0 skill."""
import cProfile
import importlib.util
import io
import pstats
import sys
import time

from factory.twin import twin, bench

SK = "<repo>/results/factory_runs/1218-060427_find_particles_X21/loop1/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("skill_try0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 75)
    pr = cProfile.Profile()
    t0 = time.time()
    pr.enable()
    res = mod.run(m, **params)
    pr.disable()
    print("total s", time.time() - t0, "n_images", res.get("n_images"))
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(28)
    print(s.getvalue()[:6000])
