"""Final test on a fresh evaluation seed: nothing is trained or tuned here, only evaluated."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from fablib import PRESETS, default_workers, our_name, run_all_targets, seed_summary
import train_general

PRIMARY    = ("graph_q", "survival")
COMPARE    = [("risk_planner", "sparse"), ("graph_q", "shaped")]
SEEDS      = (17, 18, 19)
STEPS      = 4000
EPISODES   = 1024
EVAL_SEED  = 20261217
TARGETS    = list(PRESETS)
GENERAL_TRAIN    = ["trimer", "hexagon", "double_ring", "zigzag_wire"]
GENERAL_HELD_OUT = ["periodic_trimer", "triple_ring", "ring_chain", "coronene_halo"]
SOURCES    = {"final_test": "all_targets_v2", "final_general": "general_v2"}


def reuse_checkpoints(run_name, source, root="runs"):
    """Copy every checkpoints/ folder of <root>/<source> to the same place under runs/<run_name>."""
    copied = 0
    for folder in sorted((Path(root) / source).glob("**/checkpoints")):
        dest = Path("runs") / run_name / folder.relative_to(Path(root) / source)
        if not dest.exists():
            shutil.copytree(folder, dest)
            copied += 1
    print(f"{run_name}: reusing checkpoints of {root}/{source} ({copied} folder(s) copied)")


def wilson(p, n, z=1.96):
    """95 % Wilson interval of a rate p measured in n trials."""
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def all_targets(run_name, steps, episodes, seeds, workers, targets=TARGETS):
    overall = run_all_targets(
        targets, primary=PRIMARY, compare=COMPARE, steps=steps, episodes=episodes, eval_seed=EVAL_SEED, planner=True,
        learning={}, train_targets=[], seed=seeds, carry_over=False, run_name=run_name, make_zip=False,
        workers=workers, scale_steps=True)
    table = overall.groupby(level=["target", "controller"], sort=False)[
        ["exact", "accuracy_pct", "damage_rate", "exposure", "actions"]].mean()
    low, high = wilson(table["exact"], episodes)
    table.insert(1, "exact_low", low), table.insert(2, "exact_high", high)
    table["exact_std_seeds"] = seed_summary(overall)["std"]
    path = Path("runs") / run_name / "final_test.csv"
    table.to_csv(path)
    exact = (table["exact"].unstack() * 100).reindex(targets)
    exact.loc["mean"] = exact.mean()
    print(f"\nExact completion (%) · eval seed {EVAL_SEED} · {episodes} episodes · mean of {len(seeds)} training seeds:")
    print(exact.round(1).to_string())
    print("->", path.resolve())
    return table


def general(run_name, steps, episodes, seeds, workers):
    per_seed, stats = train_general.main(
        seeds=seeds, steps=steps, workers=workers, train_targets=GENERAL_TRAIN, held_out=GENERAL_HELD_OUT,
        run_name=run_name, episodes=episodes, eval_seed=EVAL_SEED, primary=PRIMARY, compare=[("graph_q", "shaped")],
        learning={}, parallel=True)
    exact = per_seed.pivot_table(index=["held_out", "target"], columns="controller", values="exact", sort=False)
    print(f"\nOne model for all targets · exact completion (%) · eval seed {EVAL_SEED} · {episodes} episodes:")
    print((exact * 100).round(1).to_string())
    return per_seed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["targets", "general"])
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--sweeps", default="runs", help="folder that holds all_targets_v2/ and general_v2/")
    parser.add_argument("--quick", action="store_true", help="smoke test: trimer + hexagon, 1 seed, 200 steps, 8 episodes")
    args = parser.parse_args()
    pd.set_option("display.width", 220)
    workers = args.workers or default_workers()
    print(f"our model: {our_name(PRIMARY)} · {workers} worker processes")
    if args.quick:
        if args.only in (None, "targets"):
            all_targets("final_test_quick", 200, 8, SEEDS[:1], workers, ["trimer", "hexagon"])
        if args.only in (None, "general"):
            GENERAL_TRAIN, GENERAL_HELD_OUT = ["trimer", "hexagon"], ["periodic_trimer"]
            general("final_general_quick", 200, 8, SEEDS[:1], workers)
    else:
        if args.only in (None, "targets"):
            reuse_checkpoints("final_test", SOURCES["final_test"], args.sweeps)
            all_targets("final_test", STEPS, EPISODES, SEEDS, workers)
        if args.only in (None, "general"):
            reuse_checkpoints("final_general", SOURCES["final_general"], args.sweeps)
            general("final_general", STEPS, EPISODES, SEEDS, workers)
    print("FINAL_TEST_DONE")
