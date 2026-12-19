"""Model-based reinforcement learning: the agent does not know the beam's probabilities. It counts what each exposure did on ordinary and on
sensitive sites, plans with a draw from what it believes (Thompson sampling), and in the end plans with its best estimate.
python learner.py : learning curves against the kit's Q learner, same beam commands, trained in the hybrid (JAX MD) environment."""
import time
import numpy as np
from atomfab_gym import FabricationEnv, silicon_sites
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate
from exact import Exact, published
from small import T


def draw(counts, rng=None):
    """Probabilities [exchange, unintended, damage] per class and exposure: a posterior draw, or the mean without rng."""
    a = counts + [.5, .25, .05, .2]                                                 # weak prior, worth one observation
    p = a / a.sum(-1, keepdims=True) if rng is None else np.array([[rng.dirichlet(x) for x in c] for c in a])
    return p[..., :3]


def learn(env, planner, steps, seed, marks=()):
    """Returns {commands used: counts}. counts: site class x exposure x [exchange, unintended, damage, miss]."""
    rng = np.random.default_rng(seed); c = np.zeros((2, 3, 4)); obs, _ = env.reset(seed=seed); planner.solve(draw(c, rng)); out, done = {}, False
    for t in range(1, steps + 1):
        obs, _, end, cut, i = env.step(planner(obs)); site, aim = i["origin_site"], i["requested_site"]
        free = [x for x in obs["neighbors"][site] if x != aim and not obs["protected"][x] and x not in silicon_sites(obs)]
        if free or i["event"] in ("exchange", "damage"):                            # without a free neighbour a slip shows up as a miss
            c[int(aim in env.design.sensitive), i["requested_exposure"] - 1, ["exchange", "unintended", "damage", "miss"].index(i["event"])] += 1
        if t in marks: out[t] = c.copy()
        if end or cut: obs, _ = env.reset(); planner.solve(draw(c, rng))
    return out | {steps: c}


if __name__ == "__main__":
    d, s = T["trimer"]; plan = EvaluationPlan(d, s, 2000); marks = (48, 96, 192, 384, 768, 1536); P = Exact(d, s, published(s)); R = {}
    score = lambda p: (lambda v: (v["completion_rate"], v["damage_rate"], v["exposure"]["mean"]))(evaluate(plan, p, seed=5)["summaries"]["policy"])
    print("best possible", np.round(score(P), 3), flush=True)
    for seed in range(5):
        t = time.time()
        with FabricationEnv(d, s, backend="hybrid") as env: C = learn(env, P, 1536, seed, marks)
        for m in marks: R.setdefault(("model", m), []).append(score(P.solve(draw(C[m]))))
        for m in (1536, 30000):
            with FabricationEnv(d, s, backend="hybrid" if m < 2000 else "fast") as env: R.setdefault(("kit Q learner", m), []).append(score(Agent.train(env, steps=m, seed=seed)))
        print("seed", seed, "%.0f s" % (time.time() - t), flush=True)
    for k, v in R.items(): print(*k, "exact builds %.3f (worst seed %.3f)  damaged %.3f  exposure %.2f" % (np.mean(v, 0)[0], np.min(v, 0)[0], *np.mean(v, 0)[1:]))
    print("learned at 1536, last seed\n", draw(C[1536]).round(3), "\npublished\n", published(s))
