"""CPU entry point. Replay all 12 challenge fields using only requested observations."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any

import field_replay
import score
import subset
from common import DATA, read_json, require, table
from controller import MAIN_CAP
from field_replay import CFG, PREDICTIONS


def run(
    output: Path, pools: list[str], arm: str, *, include_subset: bool = True
) -> list[dict[str, Any]]:
    """Replay a detector policy on the starter images for each training set.

    Args:
        output: New folder for decisions and scores.
        pools: Training sets to compare.
        arm: Segmentation model and loss.
        include_subset: Also test the alternative abstention rule.

    Returns:
        One row per training set, gate and policy. Each error uses issued reports.

    Raises:
        ValueError: A selection is repeated, unknown or would replace previous results.
    """
    require(arm in CFG["arms"] and set(pools) <= set(CFG["pools"]), "Unknown model or pool")
    require(pools and len(pools) == len(set(pools)), "Choose distinct training pools")
    require(not output.exists(), "Choose a new output directory to keep the previous replay")
    output.mkdir(parents=True)
    records = []
    for pool, gate in itertools.product(
        pools, ("gain", "subset") if include_subset else ("gain",)
    ):
        group = f"{arm}-{pool}"
        method = field_replay if gate == "gain" else subset
        destination = output / gate / group
        actions = destination / "ledger"
        scores = destination / "results"
        method.run(DATA, PREDICTIONS, actions, arm, pool)
        score.run(actions, DATA, scores, arm=arm, pool=pool, gate=gate)
        reported = read_json(scores / "summary.json")["policies"]
        for code in (
            "low",
            "high",
            "fuse_low",
            "fuse_all",
            f"forced_{MAIN_CAP:g}",
            f"select_{MAIN_CAP:g}",
        ):
            row = reported[code]
            records.append(
                {
                    "pool": pool,
                    "arm": arm,
                    "gate": gate,
                    "policy": code,
                    "error_pp": row["mae_pp"],
                    "iou": row["iou"],
                    "coverage": row["coverage"],
                    "wrong_all": row["wrong_stop_fraction_of_all"],
                    "wrong_accepted": row["wrong_stop_fraction_of_accepted"],
                    "dwell_us_per_pixel": row["cost_proxy"] / 1024**2,
                }
            )
    table(output / "comparison.csv", records)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=CFG["arms"], default=CFG["primary"])
    p.add_argument("--pools", nargs="+", choices=CFG["pools"], default=CFG["pools"])
    p.add_argument("--gain-only", action="store_true")
    args = p.parse_args()
    for record in run(args.out, args.pools, args.arm, include_subset=not args.gain_only):
        if record["gate"] == "gain" or record["policy"].startswith(("forced", "select")):
            print(
                record["pool"],
                record["gate"],
                record["policy"],
                "MAE",
                record["error_pp"],
                "coverage",
                record["coverage"],
                "dwell",
                round(record["dwell_us_per_pixel"], 4),
            )
    print("Open", args.out / "comparison.csv")
