"""Exact optimum: mean over the evaluation starts of the DP success probability (no sampling noise)."""
import sys, numpy as np
from atomfab_gym import FabricationEnv
from evaluate import PRESETS
from exact_dp import ExactDP
name, n = sys.argv[1], int(sys.argv[2]); eval_seed = int(sys.argv[3]) if len(sys.argv) > 3 else 845319
design, settings = PRESETS[name]
seeds = np.random.default_rng(eval_seed).integers(2**31, size=n)
dp = ExactDP(); vals = []
for s in seeds:
    with FabricationEnv(design, settings, backend="fast") as env:
        obs, _ = env.reset(seed=int(s))
        if dp.key is None: dp.build(obs)
        vals.append(dp.p_success(obs))
print("%s: optimal expected exact builds %.1f / %d (mean P %.4f), value iteration %d sweeps" % (name, sum(vals), n, np.mean(vals), dp.iterations))
