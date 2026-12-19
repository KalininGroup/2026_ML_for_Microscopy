"""Our own target, trained and judged in the hybrid (molecular dynamics) environment, and the archive the kit asks for.
Target: a four-atom star, one silicon with its three neighbours all silicon. Three arms wall off the centre: the order of the moves matters.
python submit.py            trains, evaluates, writes outputs/3.18/fabrication.zip
python submit.py verify DIR reloads the saved counts in DIR and replays every attempt of our agent"""
import copy, json, pathlib, shutil, sys, time, zipfile
import numpy as np
from atomfab_gym import FabricationEnv, RunSettings, StructureDesign, silicon_sites
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate, export_report
from exact import Exact, published
from learner import draw

HERE = pathlib.Path(__file__).resolve().parent; STEPS, SEEDS, EPISODES, EVAL_SEED = 1536, (17, 29, 41), 200, 845319
nb = Lattice(4, 2).neighbors; C = 13; ARMS = sorted(int(x) for x in nb[C]); ring = sorted({int(y) for x in ARMS for y in nb[x]} - {C})
DESIGN = StructureDesign("Silicon star", 4, 2, target=tuple(sorted([C, *ARMS])), protected=(ring[0],), sensitive=tuple(ring[1:4]))
LIMITS = RunSettings(4, 24, 36)


def learn(env, planner, steps, seed):
    """learner.learn, but the plan is renewed only when the number of observations of some kind has doubled: one plan takes many seconds here."""
    rng = np.random.default_rng(seed); c = np.zeros((2, 3, 4)); obs, _ = env.reset(seed=seed); planner.solve(draw(c, rng)); last = c.copy(); seen, plans, episodes, relaxed = set(), 1, 1, 0
    for t in range(steps):
        seen.add(tuple(silicon_sites(obs))); obs, _, end, cut, i = env.step(planner(obs)); site, aim = i["origin_site"], i["requested_site"]; relaxed += int(i["relaxation_fs"] > 0)
        free = [x for x in obs["neighbors"][site] if x != aim and not obs["protected"][x] and x not in silicon_sites(obs)]
        if free or i["event"] in ("exchange", "damage"):
            c[int(aim in env.design.sensitive), i["requested_exposure"] - 1, ["exchange", "unintended", "damage", "miss"].index(i["event"])] += 1
        if end or cut:
            obs, _ = env.reset(); episodes += 1
            if (c.sum(2) >= 2 * last.sum(2) + 4).any(): planner.solve(draw(c, rng)); last = c.copy(); plans += 1
    return c, dict(episodes=episodes, plans=plans, relaxed_swaps=relaxed, distinct_layouts=len(seen))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        D = pathlib.Path(sys.argv[2]); plan = EvaluationPlan.load(D / "evaluation-plan.json"); rep = json.loads((D / "report.json").read_text())
        p = Exact(plan.structure, plan.settings, draw(np.array(json.loads((D / "agent.json").read_text())["counts"])))
        r = evaluate(plan, p, seed=rep["evaluation_seed"]); same = [a["frames"] == b["frames"] for a, b in zip(r["runs"]["policy"], rep["runs"]["policy"])]
        sys.exit(print("replayed", len(same), "attempts, identical:", sum(same)) or int(not all(same)))
    t = time.time(); best = Exact(DESIGN, LIMITS, published(LIMITS)); print("target", DESIGN.target, "protected", DESIGN.protected, "sensitive", DESIGN.sensitive, "|", len(best.to), "layouts, one plan %.0f s" % (time.time() - t), flush=True)
    models, info = {}, {}
    for s in SEEDS:
        t = time.time()
        with FabricationEnv(DESIGN, LIMITS, backend="hybrid") as env: c, i = learn(env, best, STEPS, s)
        models[s], info[s] = c, i; print("seed", s, i, "%.0f s" % (time.time() - t), flush=True)
    pol = {}
    for s in SEEDS: pol[s] = copy.copy(best).solve(draw(models[s]))
    best = copy.copy(best).solve(published(LIMITS))
    with FabricationEnv(DESIGN, LIMITS, backend="hybrid") as env: kitq = Agent.train(env, steps=STEPS, seed=SEEDS[0])
    plan = EvaluationPlan(DESIGN, LIMITS, EPISODES, backend="hybrid"); t = time.time()
    r = evaluate(plan, pol[SEEDS[0]], seed=EVAL_SEED, comparators={f"ours_seed_{s}": pol[s] for s in SEEDS[1:]} | dict(kit_q_learner=kitq, best_possible=best),
                 baselines=("random", "greedy", "dose_aware", "planner"), agent_description="Counts beam outcomes, plans exactly",
                 training=dict(backend="hybrid", steps=STEPS, seeds=list(SEEDS), reward="1 for an exact build, minus 1e-6 per exposure unit", info={str(k): v for k, v in info.items()}))
    print("evaluation %.0f s, distinct starts %d" % (time.time() - t, r["summaries"]["policy"]["distinct_starts"]))
    for n, v in r["summaries"].items(): print(f"{n:14s} valid {v['valid_episodes']} exact {v['completion_rate']:.3f} accuracy {v['accuracy_pct']['mean']:.1f} damaged {v['damage_rate']:.3f} exposure {v['exposure']['mean']:.2f} actions {v['actions']['mean']:.2f}", flush=True)
    D = HERE.parents[1] / "outputs/3.18/fabrication"; shutil.rmtree(D, ignore_errors=True); D.mkdir(parents=True)
    DESIGN.save(D / "target.json"); plan.save(D / "evaluation-plan.json"); export_report(r, D)
    (D / "agent.json").write_text(json.dumps(dict(counts=models[SEEDS[0]].tolist(), axes="site class (ordinary, sensitive) x exposure 1-3 x (exchange, unintended, damage, miss)", other_seeds={str(s): models[s].tolist() for s in SEEDS[1:]})))
    for f in ("submit.py", "exact.py", "learner.py", "small.py"): shutil.copy(HERE / f, D / f)
    with zipfile.ZipFile(D.parent / "fabrication.zip", "w", zipfile.ZIP_DEFLATED) as z: [z.write(f, f.name) for f in sorted(D.iterdir())]
    print("written", (D.parent / "fabrication.zip").stat().st_size // 1024, "kB")
