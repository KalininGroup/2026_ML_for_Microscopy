"""The starter's tabular Q learner (shaped reward, notebook defaults) on the same fresh 500 trials, fast backend."""
import sys, json, numpy as np
from atomfab_gym import FabricationEnv, RewardTransition
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.agents.reference import ExposureAgent
from evaluate import PRESETS, run, summary
WEIGHT = dict(distance=1., occupancy=.5, completion=6., geometry=.2, exposure=.08, action=.02, damage=4.)
def filled_edges(state):
    filled = state["si_at_site"].astype(bool) & state["target_si"][0].astype(bool)
    return int(filled[state["neighbors"][filled]].sum()) // 2
def shaped(t: RewardTransition):
    i, w = t.info, WEIGHT
    return dict(distance=-w["distance"] * i["distance_delta"], occupancy=w["occupancy"] * i["occupancy_delta"],
                geometry=w["geometry"] * (filled_edges(t.current) - filled_edges(t.previous)),
                completion=w["completion"] * i["success"], exposure=-w["exposure"] * i["step_exposure"],
                action=-w["action"], damage=-w["damage"] * (i["event"] == "damage"))
out = {}
for name in sys.argv[1].split(","):
    design, settings = PRESETS[name]
    seeds = np.random.default_rng(20261216).integers(2**31, size=500)
    for steps in (1536, 20000):
        with FabricationEnv(design, settings, reward_fn=shaped, backend="fast") as env:
            q = Agent.train(env, seed=17, steps=steps, epsilon=0.25, alpha=0.2, gamma=0.95)
        with FabricationEnv(design, settings, reward_fn=shaped, backend="fast") as env:
            ex = ExposureAgent.train(env, steps=steps, seed=17)
        for label, pol in (("shaped_Q", q), ("exposure", ex)):
            s = summary(run(pol, design, settings, seeds, "fast")); out[f"{name}/{label}/{steps}"] = s
            print(name, label, steps, "exact %d/500 acc %.1f%% dmg %d exp %.2f act %.2f" % (s["exact"], 100*s["accuracy"], s["damage"], s["exposure"], s["actions"]), flush=True)
json.dump(out, open("qlearn_fast_500_seed20261216.json", "w"), indent=1, default=float)
