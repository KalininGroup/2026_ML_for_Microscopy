"""exp23: Thon-ring TEM method vs the organizers' baseline off the twin's fixed scene.

Conditions per draw (seeds 101+, never 1-10): the scored scene, the stage moved to a random spot,
other specimens, and realistic=True (shot noise, real detector). Scores come from m.score() after
the run, offline only.
usage: python align/exp23_tem_bench.py COND N [FIRST]
"""
import importlib.util, sys, time
sys.path.insert(0, "vendor/TEM-view-hackathon-2026/kit"); sys.path.insert(0, "align")
import numpy as np, temview_kit as tk
from tem_thon import tem_thon

spec = importlib.util.spec_from_file_location("base", "vendor/TEM-view-hackathon-2026/challenges/02-auto-alignment/baseline_submission.py")
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)

cond, n = sys.argv[1], int(sys.argv[2])
m = tk.connect()
rows = []
first = int(sys.argv[3]) if len(sys.argv) > 3 else 101
for seed in range(first, first + n):
    rng = np.random.default_rng(seed)
    out = []
    for name, fn in (("thon", tem_thon), ("base", base.align)):
        info = m.challenge("tem-focus-stig", seed=seed)
        if cond == "move":
            m.move(*rng.uniform(-200, 200, 2))
        elif cond in ("si", "gr", "sto", "mof"):
            m.set(specimen=cond)
        elif cond == "noise":
            m.set(realistic=True)
        t = tk.Sealed(m, budget=60)
        task = {"id": "tem-focus-stig", "target": info["target"], "task": info["task"], "budget": 60}
        t0 = time.time()
        try:
            r = fn(t, task); err = f"cost {r:.3f}" if r is not None else ""
        except Exception as e:
            err = repr(e)[:60]
        sc = m.score(); m.end_challenge()
        out.append((sc["score"], t.used, time.time() - t0, err))
    print(f"{cond} seed {seed}  thon {out[0][0]:3d} ({out[0][1]} img, {out[0][2]:.0f}s) {out[0][3]}  base {out[1][0]:3d} ({out[1][1]} img) {out[1][3]}", flush=True)
    rows.append((out[0][0], out[1][0]))
r = np.array(rows)
print(f"{cond} mean thon {r[:,0].mean():.1f}  base {r[:,1].mean():.1f}  n {len(r)}")
