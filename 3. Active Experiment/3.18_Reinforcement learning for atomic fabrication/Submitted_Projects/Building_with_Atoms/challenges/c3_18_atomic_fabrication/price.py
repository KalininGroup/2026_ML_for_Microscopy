"""Choice of the exposure price in matched.py, on random designs (other seed than large.py), and why it loses: price, or budget ended."""
import numpy as np
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate
from exact import Exact, published
from gaps import design
from matched import Matched
rng = np.random.default_rng(2); R, why = [], []; PR = (.002, .006, .012, .025)
while len(R) < 30:
    d, s = design(rng); p = published(s)
    try: r = evaluate(EvaluationPlan(d, s, 200), Exact(d, s, p), seed=7, baselines=("planner",), comparators={str(c): Matched(d, s, p, c) for c in PR})
    except ValueError: continue
    v = r["summaries"]; R.append([v[k]["completion_rate"] for k in ("policy", "planner", *map(str, PR))])
    why.append([np.mean([e["metrics"]["termination"] in ("exposure_budget", "action_limit") for e in r["runs"][k]]) for k in ("policy", "planner", *map(str, PR))])
print("best possible, planner, then price", PR); print("exact builds", np.mean(R, 0).round(3)); print("ended by budget", np.mean(why, 0).round(3))
