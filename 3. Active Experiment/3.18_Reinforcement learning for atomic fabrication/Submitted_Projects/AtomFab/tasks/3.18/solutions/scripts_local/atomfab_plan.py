"""3.18 AtomFab: exact expectimax planning over the public synthetic model vs the starter baselines.

Usage (from repo root):
  gyms-data/.venv/bin/python gyms-data/scripts_local/atomfab_plan.py --preset trimer --episodes 16 --seed 845319
  gyms-data/.venv/bin/python gyms-data/scripts_local/atomfab_plan.py --preset trimer --episodes 1000 --seed 2026

Scorer: atomfab_gym.evaluation.policy.evaluate (unchanged), the same one the starter notebook calls.
The planner reads only the observation (si_at_site, neighbors, protected, budget, site_rates, mask).
site_rates columns are [intended exchange, unintended exchange, damage, miss] by site and dose, which
is the full public transition law; unintended lands uniformly on another editable empty neighbour.
"""
import argparse, json, sys, time
from functools import lru_cache
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import shortest_path
from scipy.sparse import csr_matrix

from atomfab_gym import StructureDesign, RunSettings, FabricationEnv, encode_action, legal_actions, silicon_sites
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.agents.reference import ExposureAgent
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate

PRESETS = {  # copied from hackathon/starter.ipynb cell 3
    "trimer": (StructureDesign("Bent trimer", 2, 2, target=(2, 3, 12), protected=(6,), sensitive=(4, 11)), RunSettings(2, 18, 32)),
    "hexagon": (StructureDesign("Six-site hexagon", 5, 4, target=(22, 23, 37, 38, 39, 40), protected=(2, 3), sensitive=(16, 21)), RunSettings(4, 32, 55)),
    "islands": (StructureDesign("Two silicon islands", 3, 3, target=(4, 5, 24, 25), protected=(8, 9), sensitive=(20, 21)), RunSettings(3, 20, 35, "stochastic")),
    "periodic_trimer": (StructureDesign("Periodic trimer", 2, 2, target=(0, 1, 7), protected=(6,), sensitive=(3, 4)), RunSettings(2, 18, 32)),
}
LEARNING = dict(epsilon=0.25, alpha=0.2, gamma=0.95)
WEIGHT = dict(distance=1., occupancy=.5, completion=6., geometry=.2, exposure=.08, action=.02, damage=4.)


def sparse(t):
    return float(t.info["success"])


def filled_edges(state):
    filled = state["si_at_site"].astype(bool) & state["target_si"][0].astype(bool)
    return int(filled[state["neighbors"][filled]].sum()) // 2


def shaped(t):  # starter notebook cell 10, unchanged
    i, w = t.info, WEIGHT
    return dict(distance=-w["distance"] * i["distance_delta"], occupancy=w["occupancy"] * i["occupancy_delta"],
                geometry=w["geometry"] * (filled_edges(t.current) - filled_edges(t.previous)),
                completion=w["completion"] * i["success"], exposure=-w["exposure"] * i["step_exposure"],
                action=-w["action"], damage=-w["damage"] * (i["event"] == "damage"))


class ExpectimaxPlanner:
    """Exact finite-horizon expectimax over (Si site set, actions left, exposure left).

    Value = P(exact completion) - lam_e * E[exposure] - lam_a * E[actions] (lams tiny, tie-break only).
    States whose matching distance exceeds the remaining action or exposure budget are worth 0
    minus nothing (they can never complete, so the policy is indifferent to their cost: we stop caring).
    Built lazily from the first observation of a static drawing; caches across episodes.
    """

    def __init__(self, lam_e=1e-4, lam_a=1e-5, max_states=3_000_000):
        self.lam_e, self.lam_a, self.max_states = lam_e, lam_a, max_states
        self.key = None

    def _build(self, obs):
        nb = obs["neighbors"].astype(int)
        editable = ~obs["protected"].astype(bool)
        rates = obs["site_rates"].astype(float)  # (n, dose, [x, u, d, miss])
        targets = tuple(np.flatnonzero(obs["target_si"][0]).tolist())
        n = len(nb)
        o, d = np.repeat(np.arange(n), 3), nb.ravel()
        keep = editable[o] & editable[d]
        g = csr_matrix((np.ones(keep.sum()), (o[keep], d[keep])), shape=(n, n))
        hops = shortest_path(g, directed=False, unweighted=True, indices=list(targets)).T
        tset = frozenset(targets)
        lam_e, lam_a = self.lam_e, self.lam_a

        @lru_cache(maxsize=None)
        def dist(sites):
            c = hops[list(sites)]
            r, k = linear_sum_assignment(c)
            return c[r, k].sum()

        @lru_cache(maxsize=None)
        def moves(sites):
            occ = set(sites)
            out = []
            for slot_site in sites:
                empt = [int(j) for j in nb[slot_site] if editable[j] and j not in occ]
                for dest in empt:
                    alts = [j for j in empt if j != dest]
                    out.append((slot_site, dest, alts))
            return tuple(out)

        def nxt(sites, s, dst):
            return tuple(sorted([x for x in sites if x != s] + [dst]))

        @lru_cache(maxsize=None)
        def V(sites, a, e):
            if frozenset(sites) == tset:
                return 1.0
            if a == 0 or e == 0 or dist(sites) > min(a, e):
                return 0.0
            return best(sites, a, e)[0]

        @lru_cache(maxsize=None)
        def best(sites, a, e):
            bv, bm = -1e9, None
            for s, dst, alts in moves(sites):
                for dose in range(1, min(3, e) + 1):
                    px, pu, pd, pm = rates[dst, dose - 1]
                    if not alts:
                        pm, pu = pm + pu, 0.0
                    v = px * V(nxt(sites, s, dst), a - 1, e - dose)
                    if pu:
                        v += pu * sum(V(nxt(sites, s, j), a - 1, e - dose) for j in alts) / len(alts)
                    v += pm * V(sites, a - 1, e - dose)
                    # cost terms (tie-break): immediate cost only, since the value recursion is P(success)
                    v -= lam_e * dose + lam_a
                    if v > bv + 1e-12:
                        bv, bm = v, (s, dst, dose)
            return bv, bm

        self.V, self.best = V, best

    def __call__(self, obs):
        key = (obs["neighbors"].tobytes(), obs["protected"].tobytes(), obs["target_si"].tobytes(), obs["site_rates"].tobytes())
        if key != self.key:
            self._build(obs)
            self.key = key
        by_slot = silicon_sites(obs)
        sites = tuple(sorted(by_slot))
        a, e = map(int, obs["budget"])
        _, (s, dst, dose) = self.best(sites, a, e)
        slot = by_slot.index(s)
        direction = list(obs["neighbors"][s]).index(dst)
        act = encode_action(slot, direction, dose)
        assert act in legal_actions(obs)
        return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="trimer")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=845319)
    ap.add_argument("--train-seed", type=int, default=17)
    ap.add_argument("--train-steps", type=int, default=1536)
    ap.add_argument("--no-q", action="store_true", help="skip the two Q learners and exposure agent")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    design, settings = PRESETS[args.preset]
    t0 = time.time()
    comps = {}
    if not args.no_q:
        def env(fn): return FabricationEnv(design=design, settings=settings, manual=False, reward_fn=fn)
        with env(shaped) as e1: comps["shaped_q"] = Agent.train(e1, seed=args.train_seed, steps=args.train_steps, **LEARNING)
        with env(sparse) as e2: comps["sparse_q"] = Agent.train(e2, seed=args.train_seed, steps=args.train_steps, **LEARNING)
        with env(shaped) as e3: comps["exposure"] = ExposureAgent.train(e3, steps=args.train_steps, seed=args.train_seed)
    planner = ExpectimaxPlanner()
    plan = EvaluationPlan(design, settings, episodes=args.episodes)
    rep = evaluate(plan, planner, comparators=comps, seed=args.seed, baselines=("random", "greedy", "dose_aware"),
                   agent_description="exact expectimax")
    rows = {}
    for name, s in rep["summaries"].items():
        rows[name] = dict(completion=100 * s["completion_rate"], accuracy=s["accuracy_pct"]["mean"], damage=100 * s["damage_rate"],
                          exposure=s["exposure"]["mean"], actions=s["actions"]["mean"], ms=1000 * s["inference_s"]["mean"])
    print(f"preset={args.preset} episodes={args.episodes} eval_seed={args.seed} settings={settings} wall={time.time()-t0:.1f}s")
    print(f"{'controller':12s} {'exact%':>7s} {'acc%':>6s} {'dmg%':>6s} {'expo':>6s} {'acts':>6s} {'inf_ms':>7s}")
    for k, r in rows.items():
        print(f"{('expectimax' if k == 'policy' else k):12s} {r['completion']:7.1f} {r['accuracy']:6.1f} {r['damage']:6.1f} {r['exposure']:6.2f} {r['actions']:6.2f} {r['ms']:7.2f}")
    if args.preset in PRESETS and not args.no_q:
        pass
    # exact value of the planner on the start states = model-implied completion probability (oracle bound)
    v = []
    with FabricationEnv(design, settings) as e:
        for ep in rep["runs"]["policy"]:
            v.append(planner.V(tuple(sorted(ep["initial"])), settings.actions, settings.exposure))
    print(f"model-implied P(complete) of expectimax on these starts (upper bound for any policy): {100*np.mean(v):.1f}%")
    if args.json:
        json.dump(dict(args=vars(args), rows=rows, bound=float(np.mean(v)), wall=time.time() - t0), open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
