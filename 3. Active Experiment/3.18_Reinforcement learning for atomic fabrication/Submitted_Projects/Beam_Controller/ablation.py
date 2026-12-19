"""Reward ablation: the same agent (graph_q) under every reward, with the teacher held fixed."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
from pathlib import Path

import pandas as pd

from fablib import Item, default_workers, run_items, setup_experiment

REWARDS  = ["survival", "survival_exposure", "shaped", "sparse"]
SETTINGS = {
    "planner":    dict(controller="risk_planner", gamma=1., imitation_floor=.5, imitation_until=1., lr=3e-4),
    "dose_aware": dict(controller="dose_aware", gamma=.95, imitation_floor=.1, imitation_until=.6, lr=1e-3),
    "none":       dict(controller="dose_aware", gamma=1., imitation_floor=.1, imitation_until=.6, lr=1e-3,
                       imitation=0., guide=0., prior="zero"),
}
TARGETS   = ["trimer", "hexagon"]
SEEDS     = [17, 18, 19]
STEPS     = 4000
EPISODES  = 256
EVAL_SEED = 845319
RUN_NAME  = "ablation"
PLANNER   = ("risk_planner", "sparse")
KEEP      = ("exact_completion", "accuracy_pct", "damage_events", "exposure", "actions", "termination", "valid")


def episodes_of(report):
    """Per-episode metrics of every controller (the full report with all frames is ~15 MB per cell)."""
    return {name: {k: [e["metrics"][k] for e in runs] for k in KEEP} for name, runs in report["runs"].items()}


def same_as(report, a, b):
    """Share of the paired episodes in which two controllers issued exactly the same commands."""
    return sum(x["frames"] == y["frames"] for x, y in zip(report["runs"][a], report["runs"][b])) / len(report["runs"][a])


def main(targets=TARGETS, seeds=SEEDS, steps=STEPS, episodes=EPISODES, run_name=RUN_NAME, workers=None,
         settings=None, quick=False):
    if quick:
        seeds, steps, episodes, run_name = seeds[:1], 200, 8, f"{run_name}_quick"
    root = Path("runs") / run_name
    items = []
    for t_i, target in enumerate(targets):
        for c_i, setting in enumerate(settings or SETTINGS):
            for s_i, seed in enumerate(seeds):
                exp, _, out = setup_experiment(
                    target, primary=("graph_q", REWARDS[0]), compare=[*(("graph_q", r) for r in REWARDS[1:]), PLANNER],
                    steps=steps, episodes=episodes, eval_seed=EVAL_SEED, planner=True, learning=SETTINGS[setting],
                    run_name=f"{run_name}/{setting}/seed{seed}/{target}", quiet=True)
                if (out / "episodes.json").exists():
                    print(f"  [{target} · {setting} · seed {seed}] already done")
                    continue
                items.append(Item(exp, seed, target, out / "checkpoints", order=(t_i, s_i, c_i),
                                  label=f"[{target} · {setting} · seed {seed}] ",
                                  extra=dict(out=out, setting=setting)))

    def on_done(it, result):
        report, fits = result["report"], it.exp.fits
        record = dict(target=it.name, setting=it.extra["setting"], seed=it.seed, steps=it.exp.train_steps,
                      learning=SETTINGS[it.extra["setting"]], fits={n: list(f) for n, f in fits.items()},
                      episodes=episodes_of(report),
                      same_as_risk_planner={n: same_as(report, n, "_".join(PLANNER)) for n in fits})
        it.extra["out"].joinpath("episodes.json").write_text(json.dumps(record))
        print(f"  {it.label}evaluated", flush=True)

    if items:
        run_items(items, workers or default_workers(), on_done)
    return collect(root)


def collect(root):
    """runs/<name>/ablation.csv: one row per (target, setting, reward, seed), plus the reference controllers."""
    rows = []
    for path in sorted(Path(root).glob("*/seed*/*/episodes.json")):
        rec = json.loads(path.read_text())
        for name, ep in rec["episodes"].items():
            learned = rec["fits"].get(name, [None])[0] == "graph_q"
            if not learned and (rec["setting"], rec["seed"]) != (next(iter(SETTINGS)), SEEDS[0]):
                continue
            n = len(ep["valid"])
            rows.append(dict(
                target=rec["target"], setting=rec["setting"] if learned else "reference",
                reward=rec["fits"][name][1] if learned else name, seed=rec["seed"] if learned else None,
                exact=sum(ep["exact_completion"]) / n, damage_rate=sum(d > 0 for d in ep["damage_events"]) / n,
                exposure=sum(ep["exposure"]) / n, actions=sum(ep["actions"]) / n,
                accuracy_pct=sum(ep["accuracy_pct"]) / n,
                same_as_risk_planner=rec["same_as_risk_planner"].get(name) if learned else None, episodes=n))
    table = pd.DataFrame(rows)
    if len(table):
        table.to_csv(Path(root) / "ablation.csv", index=False)
        mean = table.groupby(["target", "setting", "reward"], sort=False)[
            ["exact", "damage_rate", "exposure", "actions", "same_as_risk_planner"]].agg(["mean", "std"])
        mean.columns = [f"{m}_{s}" for m, s in mean.columns]
        mean.reset_index().to_csv(Path(root) / "ablation_summary.csv", index=False)
        print(mean.round(3).to_string())
        print("->", (Path(root) / "ablation.csv").resolve())
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", nargs="+", default=TARGETS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--settings", nargs="+", default=None, choices=list(SETTINGS))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--name", default=RUN_NAME)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 200 steps, 8 episodes")
    parser.add_argument("--collect", action="store_true", help="only rebuild ablation.csv from finished cells")
    args = parser.parse_args()
    pd.set_option("display.width", 200)
    if args.collect:
        collect(Path("runs") / args.name)
    else:
        main(args.targets, args.seeds, args.steps, run_name=args.name, workers=args.workers,
             settings=args.settings, quick=args.quick)
