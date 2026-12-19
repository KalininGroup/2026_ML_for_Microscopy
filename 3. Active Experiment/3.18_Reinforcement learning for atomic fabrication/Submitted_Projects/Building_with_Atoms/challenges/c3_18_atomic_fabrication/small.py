"""How far from the best possible are the kit's controllers on its own small targets? Fast backend, many paired episodes."""
import sys, time
from atomfab_gym import StructureDesign, RunSettings
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate
from exact import Exact, published
T = {"trimer": (StructureDesign("Bent trimer", 3, 2, target=(2, 3, 12), protected=(6,), sensitive=(4, 11)), RunSettings(2, 18, 32)),
     "islands": (StructureDesign("Two silicon islands", 3, 3, target=(4, 5, 24, 25), protected=(8, 9), sensitive=(20, 21)), RunSettings(3, 20, 35, "stochastic"))}
if __name__ == "__main__":
    for k, (d, s) in T.items():
        t = time.time(); opt = Exact(d, s, published(s)); print(k, len(opt.to), "states, solved in %.0f s" % (time.time() - t), flush=True)
        r = evaluate(EvaluationPlan(d, s, 2000), opt, seed=5, baselines=("greedy", "dose_aware", "planner"))
        for n, v in r["summaries"].items(): print(f"  {n:11s} exact builds {v['completion_rate']:.3f}  damaged {v['damage_rate']:.3f}  exposure {v['exposure']['mean']:.2f}  actions {v['actions']['mean']:.2f}", flush=True)
