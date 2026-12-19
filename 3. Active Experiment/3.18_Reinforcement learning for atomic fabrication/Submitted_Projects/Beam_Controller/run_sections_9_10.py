"""Run sections 9 (all-targets sweep) and 10 (one model for all targets) of run_controllers.ipynb as a script."""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import time

import pandas as pd

from fablib import *  # noqa: F401,F403  (PRESETS, run_all_targets, seed_summary, ...)
import train_general

# ── shared config (notebook section 2) ──
PRIMARY       = ("graph_q", "survival")
COMPARE       = [("risk_planner", "sparse"),
                 ("graph_q", "shaped"), ("guided_q", "shaped"), ("guided_q", "sparse"), ("qtable", "shaped"),
                 ("feature_q", "shaped"), ("exposure", "shaped"), ("bandit", "shaped")]
STEPS         = 4000
EPISODES      = 256
EVAL_SEED     = 845319
PLANNER       = True
LEARNING      = {}
TRAIN_TARGETS = []
WORKERS       = None

# ── all-targets sweep (section 9) ──
ALL_TARGETS   = list(PRESETS)
SWEEP_NAME    = "all_targets_v2"
TRAIN_SEEDS   = (17, 18, 19)
CARRY_OVER    = False
SCALE_STEPS   = True
SWEEP_ZIP     = False

# ── one model for all targets (section 10) ──
GENERAL_TRAIN    = ["trimer", "hexagon", "double_ring", "zigzag_wire"]
GENERAL_HELD_OUT = ["periodic_trimer", "triple_ring", "ring_chain", "coronene_halo"]
GENERAL_COMPARE  = [("graph_q", "shaped")]
GENERAL_NAME     = "general_v2"


def pct(df):
    return (df * 100).round(1).to_string()


def section_9():
    print("\n" + "=" * 20 + " Section 9 · all targets " + "=" * 20)
    overall = run_all_targets(
        ALL_TARGETS, primary=PRIMARY, compare=COMPARE, steps=STEPS, episodes=EPISODES, eval_seed=EVAL_SEED,
        planner=PLANNER, learning=LEARNING, train_targets=TRAIN_TARGETS, seed=TRAIN_SEEDS, carry_over=CARRY_OVER,
        run_name=SWEEP_NAME, make_zip=SWEEP_ZIP, workers=WORKERS, scale_steps=SCALE_STEPS)
    stats = seed_summary(overall, EPISODES)
    print("\nMean exact completion (%):")
    print(pct(stats["mean"].unstack()))
    print("\nStd across training seeds (%):")
    print(pct(stats["std"].unstack()))
    print("\nEvaluation standard error se_eval (%):")
    print(pct(stats["se_eval"].unstack()))
    print("\n->", (Path("runs") / SWEEP_NAME).resolve())


def section_10():
    print("\n" + "=" * 20 + " Section 10 · one model for all targets " + "=" * 20)
    per_seed, _ = train_general.main(
        seeds=TRAIN_SEEDS, steps=STEPS, workers=WORKERS, train_targets=GENERAL_TRAIN, held_out=GENERAL_HELD_OUT,
        run_name=GENERAL_NAME, episodes=EPISODES, eval_seed=EVAL_SEED, primary=PRIMARY, compare=GENERAL_COMPARE,
        learning=LEARNING)
    exact = per_seed.pivot_table(index=["held_out", "target"], columns="controller", values="exact", sort=False)
    print("\nMean exact completion (%) · held_out = never trained on:")
    print(pct(exact))
    spread = per_seed.pivot_table(index=["held_out", "target"], columns="controller", values="exact",
                                  aggfunc="std", sort=False)
    print("\nStd across training seeds (%):")
    print(pct(spread))


def main():
    global WORKERS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["9", "10"], help="run just one section (default: both)")
    parser.add_argument("--workers", type=int, default=WORKERS,
                        help="worker processes (default: one per CPU, capped by free memory)")
    args = parser.parse_args()
    WORKERS = args.workers or default_workers()
    print(f"{WORKERS} worker processes")

    pd.set_option("display.width", 200)
    start = time.time()
    if args.only in (None, "9"):
        section_9()
    if args.only in (None, "10"):
        section_10()
    print(f"\nDone in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
