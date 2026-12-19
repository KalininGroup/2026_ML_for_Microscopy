"""Independent uniform placement alongside the starter's synchronised random seeds."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from statistics import fmean

from common import PAPER, SAMPLES, dump, read_csv, require, sha, table
from random_control import random_summary
from starter_controls import cast


def run(study: Path, out: Path) -> None:
    """Compare every attainable k-of-four allocation with the official batch ranking."""
    results = []
    for method in ("fitted", "otsu"):
        records = cast(study / f"starter-{method}/roi_results.csv")
        runs = [
            r for r in read_csv(study / "starter-budgets/assignments.csv") if r["method"] == method
        ]
        for k in range(5):
            ordered = [r for r in runs if int(r["upgrades"]) == k]
            gate = [float(r["error_pp"]) for r in ordered if r["policy"] == "quality_gate"]
            require(len(gate) == 12, "Incomplete quality policy")
            random = [r for r in ordered if r["policy"] == "random_upgrade"]
            schedules = []
            scores = []
            for seed in range(20):
                group = [r for r in random if int(r["seed"]) == seed]
                require(len(group) == 12, "Missing random assignment")
                schedules.append(tuple(r["roi"] for r in group if "bse_high" in r["requested"]))
                scores.append(fmean(float(r["error_pp"]) for r in group))
            distribution = []
            for specimen in SAMPLES:
                low = [
                    r for r in records if r["policy"] == "always_low" and r["specimen"] == specimen
                ]
                high = [
                    r
                    for r in records
                    if r["policy"] == "always_high" and r["specimen"] == specimen
                ]
                require(
                    all(
                        x["roi"] == y["roi"]
                        and abs(y["cost_proxy"] - x["cost_proxy"] - 10 * 1024**2) < 1e-8
                        for x, y in zip(low, high, strict=True)
                    ),
                    "Misaligned or unequal upgrades",
                )
                distribution.append(
                    [
                        fmean((high if i in combo else low)[i]["error_pp"] for i in range(4))
                        for combo in itertools.combinations(range(4), k)
                    ]
                )
            exact = random_summary(distribution, fmean(gate))
            results.append(
                {
                    "method": method,
                    "k": k,
                    "gate": fmean(gate),
                    "n_seen_seeds": len(set(schedules)),
                    "seed_mean": fmean(scores),
                    "seed_min": min(scores),
                    "seed_max": max(scores),
                    **exact,
                }
            )
    out.mkdir(exist_ok=False, parents=True)
    table(out / "exact.csv", results)
    dump(
        out / "manifest.json",
        {
            "table": sha(out / "exact.csv"),
            "inputs": {
                p.relative_to(study).as_posix(): sha(p)
                for p in (
                    study / "starter-fitted/roi_results.csv",
                    study / "starter-otsu/roi_results.csv",
                    study / "starter-budgets/assignments.csv",
                )
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=PAPER / "study")
    p.add_argument("--out", type=Path, default=PAPER / "study/starter-exact")
    args = p.parse_args()
    run(args.study, args.out)
