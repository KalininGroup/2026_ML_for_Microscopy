"""Paired evaluation: every controller faces the same starts and stochastic streams (same env seeds)."""
import sys, time, json
import numpy as np
from atomfab_gym import StructureDesign, RunSettings, FabricationEnv, legal_actions, silicon_sites
from atomfab_gym.agents.reference import baseline
from risk_planner import RiskPlanner
from exact_dp import ExactDP

PRESETS = {
    "trimer": (StructureDesign("Bent trimer", 3, 2, target=(2, 3, 12), protected=(6,), sensitive=(4, 11)), RunSettings(2, 18, 32)),
    "hexagon": (StructureDesign("Six-site hexagon", 5, 4, target=(22, 23, 37, 38, 39, 40), protected=(2, 3), sensitive=(16, 21)), RunSettings(4, 32, 55)),
    "fenced_hexagon": (StructureDesign("Fenced hexagon", 5, 4, target=(22, 23, 37, 38, 39, 40), protected=(2, 3),
                                       sensitive=(21, 24, 53, 56, 20, 25, 52, 57)), RunSettings(4, 40, 70, "stochastic")),
    "double_ring": (StructureDesign("Joined rings", 5, 4, target=(22, 23, 37, 38, 39, 40, 53, 54, 55, 56)), RunSettings(5, 45, 80)),
    "periodic_trimer": (StructureDesign("Periodic trimer", 3, 2, target=(0, 1, 7), protected=(6,), sensitive=(3, 4)), RunSettings(2, 18, 32)),
    "islands": (StructureDesign("Two silicon islands", 3, 3, target=(4, 5, 24, 25), protected=(8, 9), sensitive=(20, 21)), RunSettings(3, 20, 35, "stochastic")),
}

def run(policy, design, settings, seeds, backend):
    rows = []
    for s in seeds:
        with FabricationEnv(design, settings, backend=backend) as env:
            obs, _ = env.reset(seed=int(s))
            target = obs["target_si"][0].astype(bool); exposure = actions = 0; damage = False; done = trunc = False
            while not (done or trunc):
                a = policy(obs)
                obs, r, done, trunc, info = env.step(a)
                actions += 1; exposure += info["step_exposure"]
                damage |= info["event"] in ("damage", "unstable") or info.get("failure") is not None
            occ = obs["si_at_site"].astype(bool)
            rows.append(dict(exact=bool((occ == target).all()), accuracy=float((occ & target).sum() / target.sum()),
                             damage=damage, exposure=exposure, actions=actions))
    return rows

def summary(rows):
    return dict(exact=sum(r["exact"] for r in rows), n=len(rows), accuracy=np.mean([r["accuracy"] for r in rows]),
                damage=sum(r["damage"] for r in rows), exposure=np.mean([r["exposure"] for r in rows]),
                actions=np.mean([r["actions"] for r in rows]))

if __name__ == "__main__":
    name = sys.argv[1]; n = int(sys.argv[2]); backend = sys.argv[3] if len(sys.argv) > 3 else "hybrid"
    design, settings = PRESETS[name]
    eval_seed = int(sys.argv[5]) if len(sys.argv) > 5 else 845319
    seeds = np.random.default_rng(eval_seed).integers(2**31, size=n)
    t = time.time()
    with FabricationEnv(design, settings, backend=backend) as env:
        agent = RiskPlanner.train(env, seed=17, steps=int(sys.argv[4]) if len(sys.argv) > 4 else 512)
    print("trained in %.0f s; MD rejections by #Si neighbours" % (time.time() - t), agent.md_fail, flush=True)
    agent.save(f"risk_planner_{name}_{backend}.json")
    out = {}
    agent.blocking = False
    pols = [("risk_planner", agent)]
    from math import comb
    if comb(4 * design.nx * design.ny - len(design.protected), len(design.target)) <= 80000:
        pols.append(("exact_dp", ExactDP()))
    for label, pol in pols + [(b, baseline(b, seed=3)) for b in ("random", "greedy", "dose_aware", "planner")]:
        t = time.time(); rows = run(pol, design, settings, seeds, backend); out[label] = summary(rows)
        print("%-13s exact %2d/%d  acc %.3f  damage %2d  exposure %5.2f  actions %5.2f  (%.0f s)" % (
            label, out[label]["exact"], n, out[label]["accuracy"], out[label]["damage"], out[label]["exposure"], out[label]["actions"], time.time() - t), flush=True)
    json.dump(out, open(f"results_{name}_{backend}_{n}_seed{eval_seed}.json", "w"), indent=1, default=float)
