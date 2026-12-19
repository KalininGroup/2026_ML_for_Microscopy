"""The planner on random small designs (against the best possible) and on the kit's two larger targets. python large.py"""
import sys
import numpy as np
from atomfab_gym import StructureDesign, RunSettings
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate
from exact import Exact, published
from gaps import design
from matched import Matched
BIG = {"hexagon": (StructureDesign("Six-site hexagon", 5, 4, target=(22, 23, 37, 38, 39, 40), protected=(2, 3), sensitive=(16, 21)), RunSettings(4, 32, 55)),
       "joined rings": (StructureDesign("Joined rings", 5, 4, target=(22, 23, 37, 38, 39, 40, 53, 54, 55, 56)), RunSettings(5, 45, 80))}
KIT = ("greedy", "dose_aware", "planner")
if __name__ == "__main__":
    for k, (d, s) in BIG.items():
        r = evaluate(EvaluationPlan(d, s, 1000), Matched(d, s, published(s)), seed=5, baselines=KIT)["summaries"]
        for n, v in r.items(): print(f"{k:13s}{n:11s} exact builds {v['completion_rate']:.3f}  damaged {v['damage_rate']:.3f}  exposure {v['exposure']['mean']:.2f}", flush=True)
    rng = np.random.default_rng(1); R = []
    while len(R) < 40:
        d, s = design(rng); p = published(s)
        try: r = evaluate(EvaluationPlan(d, s, 300), Exact(d, s, p), seed=7, baselines=KIT, comparators={"matched": Matched(d, s, p)})["summaries"]
        except ValueError: continue
        R.append([r[k]["completion_rate"] for k in ("policy", "matched", *KIT)])
    R = np.array(R); print("40 random designs: best possible, matched, greedy, dose_aware, planner", R.mean(0).round(3), "matched worst loss", (R[:, 0] - R[:, 1]).max().round(3))
