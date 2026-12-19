"""Reward ablation on our own targets: the no-teacher and the planner setting of ablation.py, two rewards."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
from pathlib import Path

import pandas as pd

import ablation
from ablation import EPISODES, EVAL_SEED, PLANNER, SEEDS, SETTINGS, STEPS, episodes_of, same_as
from fablib import PRESETS, Item, default_workers, run_items, scaled_steps, setup_experiment

TARGETS      = ["zigzag_wire", "four_dimers"]
REWARDS      = ["survival", "shaped"]
SETTING_KEYS = ["planner", "none"]
RUN_NAME     = "ablation_extra"


def main(targets=TARGETS, seeds=SEEDS, steps=STEPS, episodes=EPISODES, run_name=RUN_NAME, workers=None,
         settings=SETTING_KEYS, rewards=REWARDS, quick=False):
    if quick:
        seeds, steps, episodes, run_name = seeds[:1], 200, 8, f"{run_name}_smoke"
    root = Path("runs") / run_name
    items = []
    for t_i, target in enumerate(targets):
        target_steps = steps if quick else scaled_steps(steps, PRESETS[target][0])
        for c_i, setting in enumerate(settings):
            for s_i, seed in enumerate(seeds):
                exp, _, out = setup_experiment(
                    target, primary=("graph_q", rewards[0]), compare=[*(("graph_q", r) for r in rewards[1:]), PLANNER],
                    steps=target_steps, episodes=episodes, eval_seed=EVAL_SEED, planner=True,
                    learning=SETTINGS[setting], run_name=f"{run_name}/{setting}/seed{seed}/{target}", quiet=True)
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
    """ablation.collect, with the two tables named ablation_extra.csv and ablation_extra_summary.csv."""
    root = Path(root)
    table = ablation.collect(root)
    for name in ("ablation.csv", "ablation_summary.csv"):
        if (root / name).exists():
            (root / name).replace(root / name.replace("ablation", "ablation_extra"))
    print("->", (root / "ablation_extra.csv").resolve())
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", nargs="+", default=TARGETS, choices=list(PRESETS))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--settings", nargs="+", default=SETTING_KEYS, choices=list(SETTINGS))
    parser.add_argument("--rewards", nargs="+", default=REWARDS)
    parser.add_argument("--steps", type=int, default=STEPS, help="commands for targets up to six Si; scaled above")
    parser.add_argument("--name", default=RUN_NAME)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 200 steps, 8 episodes")
    parser.add_argument("--collect", action="store_true", help="only rebuild the tables from finished cells")
    args = parser.parse_args()
    pd.set_option("display.width", 200)
    if args.collect:
        collect(Path("runs") / args.name)
    else:
        main(args.targets, args.seeds, args.steps, run_name=args.name, workers=args.workers,
             settings=args.settings, rewards=args.rewards, quick=args.quick)
