"""Exp 3: where does a run spend its seconds? Wrap the helpers of a skill module with timers (development only).
usage: exp3_timing.py <skill.py> <seed> [<seed> ...]"""
import sys, time, importlib.util
import numpy as np
from factory.twin import twin, bench

skill_path = sys.argv[1]
seeds = [int(s) for s in sys.argv[2:]]
sk = bench()
spec = importlib.util.spec_from_file_location("skill_under_test", skill_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

T = {"grab": [], "shift": [], "detect": [], "analyse": [], "find_focus": []}


def wrap(name, key, info=None):
    f = getattr(mod, name)

    def g(*a, **k):
        t = time.time()
        r = f(*a, **k)
        T[key].append((round(time.time() - t, 3), info(a, r) if info else None))
        return r
    setattr(mod, name, g)


wrap("_grab", "grab", lambda a, r: (a[1], round(a[2], 3), r[0].shape[0]))
wrap("_shift", "shift")
wrap("_analyse", "analyse")
wrap("_find_focus", "find_focus")
for nm in ("_detect", "_detect_outline"):
    if hasattr(mod, nm):
        wrap(nm, "detect")

with twin(slot=29) as port:
    m = sk.connect(port)
    for seed in seeds:
        for k in T:
            T[k].clear()
        params, truth = sk.prepare(m, "find_particles", seed)
        t = time.time()
        res = mod.run(m, **params)
        tot = time.time() - t
        chk = sk.check(m, "find_particles", params, truth, res)
        print("seed", seed, params, "total %.1fs" % tot, chk)
        print(" grabs:", T["grab"])
        print(" grab sum %.1f  (n=%d)" % (sum(a for a, _ in T["grab"]), len(T["grab"])))
        print(" focus fn %.1f" % sum(a for a, _ in T["find_focus"]))
        print(" shift sum %.1f  (n=%d)" % (sum(a for a, _ in T["shift"]), len(T["shift"])))
        print(" detect sum %.1f  (n=%d)" % (sum(a for a, _ in T["detect"]), len(T["detect"])))
        print(" analyse %.1f" % sum(a for a, _ in T["analyse"]))
        print(" other (moves, sets, prep) %.1f" % (tot - sum(a for a, _ in T["grab"]) - sum(a for a, _ in T["analyse"])), flush=True)
