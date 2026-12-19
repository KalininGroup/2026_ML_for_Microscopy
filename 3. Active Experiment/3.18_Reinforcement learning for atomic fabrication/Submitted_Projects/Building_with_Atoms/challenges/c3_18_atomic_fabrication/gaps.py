"""Random small designs: how much do the kit's controllers lose against the best possible, and on which designs? python gaps.py N"""
import sys
import numpy as np
from atomfab_gym import StructureDesign, RunSettings
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate
from exact import Exact, published


def design(rng, nx=4, ny=2, atoms=3):
    """A connected-ish random target, 1-4 protected sites, 2-10 sensitive sites, starts 3-6 exchanges away."""
    n = 4 * nx * ny; t = rng.choice(n, atoms, replace=False); rest = rng.permutation(np.setdiff1d(np.arange(n), t))
    p, s = int(rng.integers(1, 5)), int(rng.integers(2, 11))
    return (StructureDesign("random", nx, ny, target=tuple(t.tolist()), protected=tuple(rest[:p].tolist()), sensitive=tuple(rest[p:p + s].tolist())),
            RunSettings(int(rng.integers(3, 7)), int(rng.integers(12, 25)), int(rng.integers(18, 41))))


if __name__ == "__main__":
    rng = np.random.default_rng(1); R = []
    while len(R) < int(sys.argv[1]):
        d, s = design(rng)
        try: r = evaluate(EvaluationPlan(d, s, 300), Exact(d, s, published(s)), seed=7, baselines=("greedy", "dose_aware", "planner"))
        except ValueError: continue   # no start at that distance
        R.append([r["summaries"][k]["completion_rate"] for k in ("policy", "greedy", "dose_aware", "planner")])
    R = np.array(R); print("mean exact builds: best possible, greedy, dose_aware, planner", R.mean(0).round(3)); g = R[:, 0] - R[:, 3]
    print("planner's loss per design: median %.3f, 90th percentile %.3f, worst %.3f" % (np.median(g), np.quantile(g, .9), g.max()))
