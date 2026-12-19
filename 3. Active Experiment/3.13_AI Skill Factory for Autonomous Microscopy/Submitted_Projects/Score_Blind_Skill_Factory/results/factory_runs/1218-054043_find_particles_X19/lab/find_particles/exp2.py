"""Experiment 2: replay seeds in factory order on ONE twin, log every registration link of the try0 skill."""
import sys, json, math, importlib.util, pickle
import numpy as np
from factory.twin import twin, bench

SEEDS = [int(a) for a in sys.argv[1:]] or [84, 339, 172]
LAB = "results/factory_runs/1218-054043_find_particles_X19/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk0", "results/factory_runs/1218-054043_find_particles_X19/loop1/find_particles/try0/skill.py")
sk0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk0)

calls = []
orig = sk0._shift
def rec(a, b, fa=None, fb=None):
    s, pk, ncc = orig(a, b, fa, fb)
    calls.append((s.copy(), pk, ncc))
    return s, pk, ncc
sk0._shift = rec

sk = bench()
with twin(slot=21) as port:
    m = sk.connect(port)
    for SEED in SEEDS:
        calls.clear()
        params, truth = sk.prepare(m, "find_particles", SEED)
        res = sk0.run(m, debug=True, **params)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print("SEED", SEED, params, ok, det)
        print("  rot", round(res.get("axes_rotation_deg", 0), 3), "ratios x", res.get("stage_step_ratio_x"), "y", res.get("stage_step_ratio_y"), "cov", round(res.get("coverage", 0), 3))
        grid = sk0._spiral(1)
        idx = {g: k for k, g in enumerate(grid)}
        pairs = []
        for (i, j) in grid:
            for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
                if nb in idx:
                    pairs.append(((i, j), nb))
        for (p, c) in zip(pairs, calls):
            print("   link", p[0], "->", p[1], "shift px", np.round(c[0], 1), "peak %.1f ncc %.2f" % (c[1], c[2]))
        pickle.dump(dict(pairs=pairs, calls=calls, res={k: v for k, v in res.items() if k not in ("tiles",)}), open(LAB + "exp2_%d.pkl" % SEED, "wb"))
