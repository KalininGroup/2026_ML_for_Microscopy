"""Recount all four warning strata, including the requests declined by both rules."""

from __future__ import annotations

import argparse
import itertools
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Any

import scale_trigger as ctrl
from common import SAMPLES, dump, read_csv, require, sha, table

INPUT = ctrl.OUTPUT.parent / "results"
Row = dict[str, Any]
PAIRS = ((False, False), (False, True), (True, False), (True, True))


def flag(r: Row) -> tuple[bool, bool]:
    """The two threshold tests on the same initial paid frame."""
    return r["D"] > 10, r["S"] > 10


def regions(rows: list[Row]) -> list[Row]:
    """Count rescues and newly induced errors in each disjoint group, with no withholding."""
    result = []
    for d, s in PAIRS:
        selected = [r for r in rows if flag(r) == (d, s)]
        result.append(
            {
                "D": int(d),
                "S": int(s),
                "n": len(selected),
                "initial": sum(r["first_error"] > 5 for r in selected),
                "fixed": sum(r["first_error"] > 5 >= r["both_error"] for r in selected),
                "induced": sum(r["both_error"] > 5 >= r["first_error"] for r in selected),
                "final": sum(r["both_error"] > 5 for r in selected),
                "mean_gain": fmean(r["first_error"] - r["both_error"] for r in selected)
                if selected
                else None,
                "extra_us": sum(r["extra"] for r in selected),
            }
        )
    require(sum(v["n"] for v in result) == len(rows), "Lost cases")
    return result


def compare(rows: list[Row]) -> list[Row]:
    """Show all monotone Boolean combinations of the two flags without fitting a rule."""
    names = ("never", "both_flags", "D", "S", "either_flag", "always")
    schedules: tuple[set[tuple[bool, bool]], ...] = (
        set(),
        {PAIRS[3]},
        set(PAIRS[2:]),
        {PAIRS[1], PAIRS[3]},
        set(PAIRS[1:]),
        set(PAIRS),
    )
    result = []
    counts = Counter(r["roi"] for r in rows)
    for name, accepted in zip(names, schedules, strict=True):
        sample = [{**r, "prob": int(flag(r) in accepted)} for r in rows]
        choices = tuple(i for i, r in enumerate(sample) if r["prob"])
        report = ctrl.forced(sample)
        check = ctrl.coverage([(sample, [choices])])
        charge = sum(r["extra"] for r in sample if r["prob"])
        result.append(
            {"rule": name, "fields_checked": len(counts), "extra_us": charge, **report, **check}
        )
    return result


def run(source: Path, out: Path) -> None:
    """Summarise the cross-tabulation after the original comparisons."""
    path = source / "cases.csv"
    allcases = [
        {
            **r,
            **{
                k: float(r[k])
                for k in (
                    "D",
                    "S",
                    "first_error",
                    "both_error",
                    "first_radius",
                    "both_radius",
                    "extra",
                    "first_us",
                )
            },
        }
        for r in read_csv(path)
        if r["cue"] == "D" and r["placement"] == "raw"
    ]
    require(len({r["case"] for r in allcases}) == len(allcases) == 133, "Repeated observation")
    breakdown: list[Row] = []
    results: list[Row] = []
    for population, name in itertools.product(("starter", "stress"), ("macro", *SAMPLES)):
        group = {"population": population, "specimen": name}
        rows = [
            r
            for r in allcases
            if r["population"] == population and name in (r["specimen"], "macro")
        ]
        breakdown.extend({**group, **r} for r in regions(rows))
        results.extend({**group, **r} for r in compare(rows))
    out.mkdir(parents=True)
    table(out / "strata.csv", breakdown)
    table(out / "combinations.csv", results)
    dump(
        out / "manifest.json",
        {
            "input": sha(source / "result.json"),
            "outputs": {f: sha(out / f) for f in ("strata.csv", "combinations.csv")},
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--source", type=Path, default=INPUT)
    args = cli.parse_args()
    run(args.source, args.out)
