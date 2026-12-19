"""Rebuild the Challenge 3.19 scorecard, acquisition traces and calibration checks on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path

import field_replay
import scale_calibration
import scale_demo
import scale_fixed_requests
import scale_long_readout
import scale_native_score
import scale_protocol
import scale_repeat_score
import scale_sentinel_live
import scale_validation
import score
from common import DATA, PAPER, read_json, require, table
from scale_scorecard import FOLLOW, official, starter_trace


def reproduce(out: Path, *, include_native: bool = True) -> None:
    """Refit thresholds, replay saved network responses and compare all scorecard rows.

    Args:
        out: A new directory that can hold the per-field masks, actions and scores.
        include_native: Include the matched 512 and 1024 fits and execution repeats.
    """
    out.mkdir(parents=True, exist_ok=False)
    scale_protocol.refit(out)
    for method in ("fitted", "otsu"):
        result = f"starter-{method}/roi_results.csv"
        scale_demo.compare(out / result, PAPER / "study" / result, ("policy", "roi"))
    for name in ("budgets.csv", "random_seeds.csv", "assignments.csv"):
        keys: tuple[str, ...] = ("method", "upgrades")
        if name != "random_seeds.csv":
            keys += ("policy",)
        if name != "budgets.csv":
            keys += ("seed",)
        if name == "assignments.csv":
            keys += ("roi",)
        scale_demo.compare(
            out / "starter-budgets" / name, PAPER / "study/starter-budgets" / name, keys
        )
    print(
        "Both public baselines matched at seed 17 and across five budgets and 20 seeds.",
        flush=True,
    )

    print("Replaying the original 256 policy and the fixed acquisition schedules.", flush=True)
    actions = out / "initial-requests"
    field_replay.run(DATA, field_replay.PREDICTIONS, actions, "aloe_pair", "compact")
    score.run(
        actions,
        DATA,
        out / "results-v2/aloe_pair-compact",
        arm="aloe_pair",
        pool="compact",
        gate="gain",
    )
    scale_demo.run(out / "scale-v1")

    print("Estimating errors and fitting cutoffs within each training pair.", flush=True)
    new = out / "follow-up"
    scale_calibration.fit(FOLLOW / "donors.csv", new / "calibration")
    rules = new / "calibration/rules.json"
    require(
        read_json(rules) == read_json(FOLLOW / "calibration/rules.json"),
        "Training-only calibration differs from the stored rules",
    )
    trace = scale_sentinel_live.run(
        ("trained", "trained-selective", "trained-early", "sentinel"),
        "starter",
        out / "trace",
        blind=False,
    )
    trace_file = new / "starter-trace.csv"
    table(trace_file, starter_trace(trace))
    scale_demo.compare(trace_file, FOLLOW / trace_file.name, ("field",))
    print("Scoring the requests and enumerating the equal-cost alternatives.", flush=True)
    scale_validation.run(rules, new / "decisions")
    scale_long_readout.run(new / "long")
    draws = new / "network-draws.csv"
    table(draws, scale_protocol.random_scores(out, out))
    scale_demo.compare(
        draws, FOLLOW / draws.name, ("detector", "grid", "long_per_specimen", "seed", "specimen")
    )
    if include_native:
        print("Rescoring saved native and repeat masks.", flush=True)
        scale_native_score.score(PAPER / "runs/native-v1", out / "native-v1")
        scale_fixed_requests.run(out, new / "readout")
        scale_repeat_score.score(
            PAPER / "runs/scale-repeat-v1", PAPER / "runs/scale-v1", new / "repeats"
        )

    rows = official(include_native=include_native, study=out)
    table(out / "official.csv", rows)
    reference = FOLLOW / "official.csv"
    if include_native:
        count = scale_demo.compare(out / "official.csv", reference, ("method", "specimen"))
        print(f"Matched {count} scorecard rows.")
    print("Twelve starter decisions", trace_file)
    print("Decision traces and masks", out / "trace")
    print("Complete results", out / "official.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="New results directory")
    cli.add_argument(
        "--original-grids", action="store_true", help="Skip the native and repeat study"
    )
    options = cli.parse_args()
    reproduce(options.out, include_native=not options.original_grids)
