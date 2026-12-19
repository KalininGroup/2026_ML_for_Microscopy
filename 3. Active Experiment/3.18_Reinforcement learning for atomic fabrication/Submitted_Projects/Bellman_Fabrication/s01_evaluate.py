# Model-based control for AtomFab Gym: solve the Bellman equation of the beam-exchange process
# exactly, from the transition table that every observation carries, and act on it.
# The challenge's own `evaluate` runs our controller and the library baselines on identical starts,
# identical per-decision random streams and the hybrid JAX MD backend.
#
# Style note: everything is flat except one function, `policy`, because the Gymnasium evaluation
# API takes a callable observation -> action.
import itertools
import json
import pathlib
import sys
import time
import numpy as np
from atomfab_gym import RunSettings, StructureDesign
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate

# --- settings ---
TASK = sys.argv[1] if len(sys.argv) > 1 else "trimer"
EPISODES = int(sys.argv[2]) if len(sys.argv) > 2 else 200
EVAL_SEED = 845319            # the starter notebook's evaluation seed
BACKEND = "hybrid"            # required by the challenge
HORIZON = {"trimer": 18, "periodic_trimer": 18, "islands": 6}[TASK]   # look-ahead in beam actions
LAMBDA_EXPOSURE = float(sys.argv[3]) if len(sys.argv) > 3 else 0.002   # per exposure unit
LAMBDA_ACTION = 0.001         # value of one beam action
WITH_BASELINES = (sys.argv[4] != "nobase") if len(sys.argv) > 4 else True
BASELINES = ("random", "greedy", "dose_aware", "planner") if WITH_BASELINES else ()
TAG = TASK + ("" if len(sys.argv) <= 3 else "_lam%g" % LAMBDA_EXPOSURE)
OUT_DIR = "results"
TASKS = {
    "trimer": (StructureDesign("Bent trimer", 3, 2, target=(2, 3, 12), protected=(6,),
                               sensitive=(4, 11)), RunSettings(2, 18, 32)),
    "periodic_trimer": (StructureDesign("Periodic trimer", 3, 2, target=(0, 1, 7),
                                        protected=(6,), sensitive=(3, 4)), RunSettings(2, 18, 32)),
    "islands": (StructureDesign("Two silicon islands", 3, 3, target=(4, 5, 24, 25),
                                protected=(8, 9), sensitive=(20, 21)),
                RunSettings(3, 20, 35, "stochastic")),
}
design, settings = TASKS[TASK]
pathlib.Path(OUT_DIR).mkdir(exist_ok=True)
STATS = {"decisions": 0, "states": [], "seconds": [], "start_values": []}


def policy(obs):
    # --- read the current state and the model from the observation ---
    t0 = time.time()
    si = np.flatnonzero(obs["si_at_site"])
    target = frozenset(np.flatnonzero(obs["target_si"][0]).tolist())
    editable = obs["protected"] == 0
    nbr = obs["neighbors"]
    rates = obs["site_rates"]          # [site, exposure-1, (intended, unintended, damage, miss)]
    dose_left = int(obs["budget"][1])
    steps_left = int(obs["budget"][0])
    start = frozenset(si.tolist())
    horizon = min(HORIZON, steps_left)

    # --- states reachable within the horizon (one Si moves one hop per action) ---
    levels = [{start}]
    seen = {start}
    for h in range(horizon):
        nxt = set()
        for s in levels[-1]:
            if s == target:
                continue
            for i in s:
                for j in nbr[i]:
                    j = int(j)
                    if editable[j] and j not in s:
                        s2 = (s - {i}) | {j}
                        if s2 not in seen:
                            seen.add(s2)
                            nxt.add(s2)
        levels.append(nxt)
    states = list(seen)

    # --- value at the end of the look-ahead ---
    # If the horizon covers the whole action budget, an unfinished configuration is worth 0, as in
    # the environment. If it is shorter, an unfinished configuration still has actions left, so it
    # gets r^d: the chance of making each of its d remaining hops before any damage, with retries
    # (r = best p_int / (p_int + p_dmg) over exposures, median over sites). Without this, a short
    # horizon pushes the plan toward high, damaging exposures to finish early.
    truncated = horizon < steps_left
    r_site = np.max(rates[:, :, 0] / np.maximum(rates[:, :, 0] + rates[:, :, 2], 1e-12), axis=1)
    r_hop = float(np.median(r_site[editable]))
    tl = sorted(target)
    hop = {}
    for t in tl:
        # hop distances to target site t through unprotected sites
        dist = {t: 0}
        frontier = [t]
        while frontier:
            new_frontier = []
            for u in frontier:
                for w in nbr[u]:
                    w = int(w)
                    if editable[w] and w not in dist:
                        dist[w] = dist[u] + 1
                        new_frontier.append(w)
            frontier = new_frontier
        hop[t] = dist
    perms = list(itertools.permutations(range(len(tl))))
    V = {}
    for s in states:
        if s == target:
            V[s] = 1.0
        elif not truncated:
            V[s] = 0.0
        else:
            sl = sorted(s)
            d = min(sum(hop[tl[pi[a]]].get(sl[a], 99) for a in range(len(sl))) for pi in perms)
            V[s] = r_hop ** d

    # --- finite-horizon value iteration: V_h(S) = best expected value with h actions left ---
    best_root = None
    for h in range(1, horizon + 1):
        V_new = {}
        for s in states:
            if s == target:
                V_new[s] = 1.0
                continue
            best = 0.0
            for i in s:
                free = [int(j) for j in nbr[i] if editable[int(j)] and int(j) not in s]
                for j in free:
                    s_int = (s - {i}) | {j}
                    others = [k for k in free if k != j]
                    for e in (1, 2, 3):
                        if e > dose_left:
                            continue
                        p_int, p_un, p_dmg, p_miss = [float(x) for x in rates[j, e - 1]]
                        val = p_int * V.get(s_int, 0.0) + p_miss * V[s]
                        if others:
                            for k in others:
                                val += p_un / len(others) * V.get((s - {i}) | {k}, 0.0)
                        else:
                            val += p_un * V[s]
                        val -= LAMBDA_EXPOSURE * e + LAMBDA_ACTION
                        if val > best:
                            best = val
                        if h == horizon and s == start and (best_root is None or val > best_root[0]):
                            best_root = (val, i, j, e)
            V_new[s] = best
        V = V_new
    # predicted value at an episode start: the controller's own forecast of its success odds
    if steps_left == settings.actions:
        STATS["start_values"].append(float(V.get(start, 0.0)))

    # --- translate (Si site, target site, exposure) into the Gym's joint command ---
    action = None
    if best_root is not None:
        _, i, j, e = best_root
        slot = int(obs["atom_at_site"][i])
        direction = int(list(nbr[i]).index(j))
        action = 9 * slot + 3 * direction + (e - 1)
    legal = np.flatnonzero(obs["action_mask"])
    if action is None or action not in legal:
        action = int(legal[0])
    STATS["decisions"] += 1
    STATS["states"].append(len(states))
    STATS["seconds"].append(time.time() - t0)
    return int(action)


# --- the challenge's paired evaluation ---
plan = EvaluationPlan(design, settings, episodes=EPISODES, manual=False, backend=BACKEND)
t0 = time.time()
report = evaluate(plan, policy, seed=EVAL_SEED, baselines=BASELINES,
                  agent_description="Bellman-optimal finite-horizon controller on the observed rate table",
                  training={"method": "exact finite-horizon value iteration, no training data",
                            "horizon": HORIZON, "lambda_exposure": LAMBDA_EXPOSURE,
                            "lambda_action": LAMBDA_ACTION, "backend": BACKEND})
rows = {}
for name, s in report["summaries"].items():
    rows[name] = {"completion": s["completion_rate"], "damage": s["damage_rate"],
                  "accuracy_pct": s["accuracy_pct"]["mean"], "exposure": s["exposure"]["mean"],
                  "actions": s["actions"]["mean"]}
out = {"task": TASK, "episodes": EPISODES, "eval_seed": EVAL_SEED, "backend": BACKEND,
       "horizon": HORIZON, "lambda_exposure": LAMBDA_EXPOSURE, "lambda_action": LAMBDA_ACTION,
       "summary": rows, "decisions": STATS["decisions"],
       "predicted_value_at_start": float(np.mean(STATS["start_values"])) if STATS["start_values"] else None,
       "mean_states": float(np.mean(STATS["states"])) if STATS["states"] else 0,
       "mean_decision_s": float(np.mean(STATS["seconds"])) if STATS["seconds"] else 0,
       "wall_s": round(time.time() - t0, 1)}
json.dump(out, open(OUT_DIR + "/eval_" + TAG + ".json", "w"), indent=1)
json.dump(report, open(OUT_DIR + "/report_" + TAG + ".json", "w"), default=str)
print(TAG, "%d episodes, %.0f s; predicted value at start %s; mean %.0f states, %.2f s per decision"
      % (EPISODES, out["wall_s"], out["predicted_value_at_start"], out["mean_states"], out["mean_decision_s"]))
for name, r in rows.items():
    print("  %-10s completion %.2f  damage %.2f  accuracy %5.1f%%  exposure %5.2f  actions %5.2f"
          % (name, r["completion"], r["damage"], r["accuracy_pct"], r["exposure"], r["actions"]))
