"""Evaluate frozen plain, directional and orientation-scrambled policies on the three date groups."""

import argparse
import json
from pathlib import Path

from last.training import batch_rollout

from .checkpoints import ROOT
from .checkpoints import load as load_checkpoint
from .dagger import load, starts_of, summarize
from .groups import GROUPS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("plain", "rich", "placebo"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--tables", type=Path, default=ROOT / "tables")
    args = parser.parse_args()
    if args.arm == "placebo" and args.tables == ROOT / "tables":
        parser.error("Pass --tables pointing at the output of experiments.scrambling")
    results = {}
    for group, volumes in GROUPS.items():
        model = load_checkpoint(group, args.arm)
        starts = starts_of(load(volumes, args.tables))
        for cap in (25, 50):
            rows, _, _ = batch_rollout(
                starts,
                cap,
                model["ch"],
                model["mean"],
                model["std"],
                model=model["model"],
                reserve=True,
                rscore="lmin",
            )
            summary = summarize(rows)
            results[f"{group}_cap{cap}_reserve_lmin"] = {
                name: summary[name] for name in ("macro", "mean_charges", "outcomes")
            }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(results, output, indent=2)


if __name__ == "__main__":
    main()
