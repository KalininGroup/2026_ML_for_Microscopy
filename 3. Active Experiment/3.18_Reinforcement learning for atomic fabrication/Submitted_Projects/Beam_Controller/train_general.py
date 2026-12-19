"""Train ONE graph_q model jointly on several targets and test it zero-shot on targets it never saw."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
from pathlib import Path

import pandas as pd

from fablib import (BACKEND, EVAL_CHUNK, PRESETS, EvaluationPlan, Item, _Pool, _eval_chunk, _report,
                    default_workers, export_report, our_name, run_generalization, run_items, setup_experiment, slug,
                    state_coverage, summary_rows, train_and_evaluate, training_record)

PRIMARY       = ("graph_q", "survival")
COMPARE       = [("graph_q", "shaped")]
TRAIN_TARGETS = ["trimer", "hexagon", "double_ring", "zigzag_wire"]
HELD_OUT      = ["periodic_trimer", "triple_ring", "ring_chain", "coronene_halo"]
SEEDS         = [17, 18, 19]
STEPS         = 4000
EPISODES      = 256
EVAL_SEED     = 845319
RUN_NAME      = "general"

METRICS = ["exact", "accuracy_pct", "damage_rate", "exposure", "actions", "unseen_states"]
REFERENCES = ["greedy", "dose_aware", "planner"]


def check_scenario(targets):
    """All targets of one model must share a scenario (fabrication and stochastic are not mixed)."""
    unknown = [t for t in targets if t not in PRESETS]
    if unknown:
        raise ValueError(f"Unknown targets {unknown}; choose from {list(PRESETS)}")
    scenarios = {t: PRESETS[t][1].scenario for t in targets}
    if len(set(scenarios.values())) > 1:
        raise ValueError(f"TRAIN_TARGETS and HELD_OUT must share one scenario, got {scenarios}. "
                         "Train a separate model for the other scenario.")
    return next(iter(scenarios.values()))


def report_rows(report, seed, target, held_out, visited):
    """One row per controller; unseen_states = share of decisions made in a state never visited in training."""
    rows = []
    for row in summary_rows(report):
        seen = visited.get(row["controller"])
        unseen = None if seen is None else state_coverage(report["runs"][row["controller"]], seen)["unseen_fraction"]
        rows.append(dict(seed=seed, target=target, held_out=held_out, **row, unseen_states=unseen))
    return rows


def run_seed(seed, steps, episodes, run_name, workers, train_targets, held_out, primary=PRIMARY, compare=COMPARE,
             eval_seed=EVAL_SEED, learning=None):
    main_target, rest = train_targets[0], train_targets[1:]
    exp, eval_tasks, out = setup_experiment(
        main_target, primary=primary, compare=compare, steps=steps, episodes=episodes, eval_seed=eval_seed,
        planner=True, learning=learning, train_targets=rest, eval_targets=rest + held_out, run_name=f"{run_name}/seed{seed}")
    ckpt = out / "checkpoints"
    agents, report = train_and_evaluate(exp, seed, ckpt_dir=ckpt, workers=workers)
    general = run_generalization(exp, agents, eval_tasks, out, planner=True)

    visited = {n: {tuple(v) for v in json.loads((ckpt / f"{n}-meta.json").read_text())["visited"]} for n in exp.fits}
    key = {PRESETS[t][0].name: t for t in train_targets + held_out}
    rows = report_rows(report, seed, main_target, False, visited)
    for name, rep in general.items():
        rows += report_rows(rep, seed, key[name], rep["held_out"], visited)
    return rows


def run_parallel(seeds, steps, episodes, run_name, workers, train_targets, held_out, primary=PRIMARY,
                 compare=COMPARE, eval_seed=EVAL_SEED, learning=None, baselines=REFERENCES):
    """run_seed for every seed at once, with the zero-shot evaluation on the worker pool."""
    main_target, rest = train_targets[0], train_targets[1:]
    setups = []
    for i, seed in enumerate(seeds):
        exp, eval_tasks, out = setup_experiment(
            main_target, primary=primary, compare=compare, steps=steps, episodes=episodes, eval_seed=eval_seed,
            planner=True, learning=learning, train_targets=rest, eval_targets=rest + held_out,
            run_name=f"{run_name}/seed{seed}", quiet=i > 0)
        setups.append((seed, exp, eval_tasks, out))

    items = [Item(exp, seed, exp.design.name, out / "checkpoints", order=(i,), label=f"[seed {seed}] ")
             for i, (seed, exp, _, out) in enumerate(setups)]
    trained = run_items(items, workers)

    spans = lambda n: [(a, min(a + EVAL_CHUNK, n)) for a in range(0, n, EVAL_CHUNK)]
    tasks = setups[0][2]
    plans = {design.name: EvaluationPlan(design, settings, episodes=episodes, backend=BACKEND)
             for design, settings in tasks}
    learned = {seed: {n: a for n, a in trained[it]["agents"].items() if getattr(type(a), "MULTI_TASK", False)}
               for it, (seed, *_) in zip(items, setups)}
    runs = {}
    pool = _Pool(workers)

    def add(key, plan, agent, big):
        for a, b in spans(plan.episodes):
            runs.setdefault(key, {})
            pool.add((-big, key[0] is None, a), _eval_chunk, (plan, eval_seed, key[2], agent, a, b),
                     lambda rows, key=key, a=a: runs[key].__setitem__(a, rows), f"{key[1]} {key[2]} seed{key[0]} {a}")

    for design, _ in tasks:
        plan, big = plans[design.name], design.dopant_count
        for seed in seeds:
            for name, agent in learned[seed].items():
                add((seed, design.name, name), plan, agent, big)
        for name in baselines:
            add((None, design.name, name), plan, None, big)
    print(f"  zero-shot evaluation: {len(tasks)} target(s) x {len(seeds)} seed(s) · {pool.count} jobs"
          f" on {workers} worker processes ...", flush=True)
    from time import perf_counter
    started = perf_counter()
    pool.run()
    print(f"  all {pool.count} evaluation jobs done in {perf_counter() - started:.1f} s", flush=True)

    join = lambda parts: [row for _, rows in sorted(parts.items()) for row in rows]
    key = {PRESETS[t][0].name: t for t in train_targets + held_out}
    rows = []
    for it, (seed, exp, _, out) in zip(items, setups):
        ckpt = out / "checkpoints"
        visited = {n: {tuple(v) for v in json.loads((ckpt / f"{n}-meta.json").read_text())["visited"]}
                   for n in exp.fits}
        rows += report_rows(trained[it]["report"], seed, main_target, False, visited)
        trained_on = {exp.design.name} | {d.name for d, _ in exp.train_tasks}
        names = [n for n in exp.fits if n in learned[seed]]
        general = {}
        for design, _ in tasks:
            target_runs = {names[0]: join(runs[(seed, design.name, names[0])])}
            target_runs.update({n: join(runs[(None, design.name, n)]) for n in baselines})
            target_runs.update({n: join(runs[(seed, design.name, n)]) for n in names[1:]})
            rep = _report(plans[design.name], target_runs, eval_seed, names[0], training_record(exp, None))
            rep["primary_name"], rep["held_out"] = names[0], design.name not in trained_on
            general[design.name] = rep
            folder = out / "generalization" / slug(design.name)
            export_report(rep, folder)
            print(f"\n=== seed {seed} · {design.name} ({'held out' if rep['held_out'] else 'seen'})"
                  f" -> {(folder / 'report.html').resolve()}")
            print(pd.DataFrame(summary_rows(rep)).set_index("controller").to_string())
            rows += report_rows(rep, seed, key[design.name], rep["held_out"], visited)
        (out / "generalization.json").write_text(json.dumps(
            {n: dict(held_out=r["held_out"], rows=summary_rows(r)) for n, r in general.items()}, indent=2))
    return rows


def main(seeds=None, steps=None, quick=False, workers=None, train_targets=None, held_out=None, run_name=None,
         episodes=None, eval_seed=None, primary=None, compare=None, learning=None, parallel=True):
    """Every option defaults to the constant of the same name at the top of this file."""
    seeds, steps, episodes, run_name = list(seeds or SEEDS), steps or STEPS, episodes or EPISODES, run_name or RUN_NAME
    eval_seed = EVAL_SEED if eval_seed is None else eval_seed
    primary, compare = tuple(primary or PRIMARY), [tuple(c) for c in (COMPARE if compare is None else compare)]
    train_targets, held_out = list(train_targets or TRAIN_TARGETS), list(HELD_OUT if held_out is None else held_out)
    if set(train_targets) & set(held_out):
        raise ValueError(f"Targets both trained and held out: {sorted(set(train_targets) & set(held_out))}")
    if quick:
        seeds, steps, episodes, run_name = seeds[:1], min(steps, 200), 4, f"{run_name}_quick"
    scenario = check_scenario(train_targets + held_out)
    workers = workers or default_workers()
    print(f"{scenario} · train {train_targets} · held out {held_out} · seeds {seeds} · {steps} steps"
          f" · {episodes} episodes · {workers} workers")

    if parallel:
        rows = run_parallel(seeds, steps, episodes, run_name, workers, train_targets, held_out, primary, compare,
                            eval_seed, learning)
    else:
        rows = []
        for seed in seeds:
            print(f"\n════ seed {seed} ════")
            rows += run_seed(seed, steps, episodes, run_name, workers, train_targets, held_out, primary, compare,
                             eval_seed, learning)

    root = Path("runs") / run_name
    order = {t: i for i, t in enumerate(train_targets + held_out)}
    per_seed = pd.DataFrame(rows).sort_values(["seed", "target"], key=lambda c: c.map(order) if c.name == "target" else c,
                                              kind="stable")
    per_seed = per_seed[["seed", "target", "controller", "held_out", *METRICS]]
    per_seed.to_csv(root / "generalization.csv", index=False)

    stats = per_seed.groupby(["target", "controller", "held_out"], sort=False)[METRICS].agg(["mean", "std"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    stats = stats.reset_index().sort_values("target", key=lambda c: c.map(order), kind="stable")
    stats.to_csv(root / "generalization_summary.csv", index=False)

    ours = our_name(primary)
    exact = per_seed.groupby(["controller", "held_out"])["exact"].mean().unstack() * 100
    exact = exact.rename(columns={False: "train", True: "held_out"}).rename_axis(columns=None).reindex(
        [ours, *(f"{k}_{r}" for k, r in compare), *REFERENCES]).reindex(columns=["train", "held_out"])
    exact["gap"] = exact["held_out"] - exact["train"]
    print(f"\nMean exact % over {len(seeds)} seed(s) · {ours} = our model ({primary[0]} trained on {primary[1]})")
    print(exact.round(1).to_string())
    print("\n->", (root / "generalization.csv").resolve())
    print("->", (root / "generalization_summary.csv").resolve())
    return per_seed, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="training seeds (default: 17 18 19)")
    parser.add_argument("--steps", type=int, default=STEPS, help="training beam commands per fit")
    parser.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 200 steps, 4 episodes")
    parser.add_argument("--train", nargs="+", default=TRAIN_TARGETS, help="targets trained jointly (first = main)")
    parser.add_argument("--held-out", nargs="*", default=HELD_OUT, help="targets only evaluated, never trained on")
    parser.add_argument("--name", default=RUN_NAME, help="output folder under runs/ (default: general)")
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: default_workers())")
    parser.add_argument("--sequential", action="store_true",
                        help="old path: one seed after another, zero-shot evaluation in the main process")
    args = parser.parse_args()
    main(args.seeds, args.steps, args.quick, workers=args.workers, train_targets=args.train, held_out=args.held_out,
         run_name=args.name, parallel=not args.sequential)
