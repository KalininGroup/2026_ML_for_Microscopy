"""Which reward works? Kit's bent trimer, 2000 paired attempts per agent.
1. The kit's Q learner with five rewards, same commands: 1536 in the hybrid environment (as the rules ask), then 30 000 in the fast one.
2. The best possible policy when every exposure unit has a price: what does sparing the beam cost in failed builds?
python rewards.py [SEEDS] -> outputs/3.18/rewards.json"""
import json, sys
from multiprocessing import Pool
import numpy as np
from atomfab_gym import FabricationEnv
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate
from exact import Exact, published
from small import T
W = dict(distance=1., occupancy=.5, completion=6., geometry=.2, exposure=.08, action=.02, damage=4.)      # the starter notebook's weights


def edges(s): f = s["si_at_site"].astype(bool) & s["target_si"][0].astype(bool); return int(f[s["neighbors"][f]].sum()) // 2


def shaped(t, w=W):
    i = t.info; return float(-w["distance"] * i["distance_delta"] + w["occupancy"] * i["occupancy_delta"] + w["geometry"] * (edges(t.current) - edges(t.previous)) + w["completion"] * i["success"]
                             - w["exposure"] * i["step_exposure"] - w["action"] - w["damage"] * (i["event"] == "damage"))


REWARDS = {"build only (sparse)": lambda t: float(t.info["success"]),
           "build, minus damage": lambda t: float(t.info["success"]) - float(t.info["event"] == "damage"),
           "build + steps towards the target": lambda t: 6. * t.info["success"] - 1. * t.info["distance_delta"],
           "kit's shaped": shaped,
           "kit's shaped, no damage term": lambda t: shaped(t, W | dict(damage=0.)),
           "kit's shaped, exposure price x 6": lambda t: shaped(t, W | dict(exposure=.5))}
KEYS = ("completion_rate", "damage_rate", "exposure", "actions")


def score(p, d, s):
    v = evaluate(EvaluationPlan(d, s, 2000), p, seed=5)["summaries"]["policy"]; return [v[k]["mean"] if isinstance(v[k], dict) else v[k] for k in KEYS]


def one(a):
    name, steps, seed = a; d, s = T["trimer"]
    with FabricationEnv(d, s, reward_fn=REWARDS[name], backend="hybrid" if steps < 2000 else "fast") as env: return score(Agent.train(env, steps=steps, seed=seed), d, s)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5; J = [(r, m, k) for m in (1536, 30000) for r in REWARDS for k in range(n)]; out = dict(q=[], price=[])
    with Pool(12) as p: R = p.map(one, J, chunksize=1)
    for m in (1536, 30000):
        for r in REWARDS:
            x = np.array([v for j, v in zip(J, R) if j[:2] == (r, m)]); out["q"].append(dict(reward=r, steps=m, each=x.tolist()))
            print(f"REW {m:6d} {r:34s} exact {x[:,0].mean():.3f} (worst {x[:,0].min():.3f})  damaged {x[:,1].mean():.3f}  exposure {x[:,2].mean():.2f}  actions {x[:,3].mean():.2f}", flush=True)
    d, s = T["trimer"]; P = Exact(d, s, published(s))
    for c in (1e-6, .002, .005, .01, .02, .03, .05):
        x = score(P.solve(published(s), c), d, s); out["price"].append(dict(price=c, each=x)); print(f"PRICE {c:.3f} exact {x[0]:.3f} damaged {x[1]:.3f} exposure {x[2]:.2f} actions {x[3]:.2f}", flush=True)
    json.dump(out, open("../../outputs/3.18/rewards.json", "w")); print("REWARDS DONE")
