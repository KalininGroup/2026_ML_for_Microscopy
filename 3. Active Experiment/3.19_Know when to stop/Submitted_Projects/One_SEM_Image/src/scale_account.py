"""Separate errors in carbide amount from pixels that cancel in the area measurement."""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from common import PAPER, SAMPLES, dump, read_csv, require, sha, table

Row = dict[str, Any]
CROP = 1024**2
SIDES = (128, 256, 512, 1024)
REPETITIONS = (1701, 4321, 12347)
MEASURES = (
    "error_pp",
    "changed_pp",
    "cancelled_pp",
    "excess_pp",
    "missed_pp",
    "signed_pp",
    "iou",
    "miss",
)


def partition(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    """Partition a confusion matrix before *any* averaging. All locations have equal area."""
    require(
        all(type(x) is int and x >= 0 for x in (tn, fp, fn, tp)) and tp + fn > 0, "Invalid counts"
    )
    n = tn + fp + fn + tp
    factor = 100 / n
    cancelled = 2 * min(fp, fn)
    require(abs(fp - fn) + cancelled == fp + fn, "Quantity identity failed")
    return {
        "error_pp": abs(fp - fn) * factor,
        "changed_pp": (fp + fn) * factor,
        "cancelled_pp": cancelled * factor,
        "excess_pp": fp * factor,
        "missed_pp": fn * factor,
        "signed_pp": (fp - fn) * factor,
        "iou": tp / (tp + fn + fp),
        "miss": int(20 * abs(fp - fn) > n),
    }


def _source(folder: Path) -> list[Row]:
    """Require one DINOv2 result for each image, seed and matching train/test grid."""
    observations = []
    with gzip.open(folder / "counts.csv.gz", "rt", encoding="utf-8-sig", newline="") as stream:
        for x in csv.DictReader(stream):
            if (
                x["model"] != "dinov2"
                or int(x["k"])
                or int(x["tile"])
                or x["train"] != x["deploy"]
            ):
                continue
            matrix = tuple(int(x[key]) for key in ("cm00", "cm01", "cm10", "cm11"))
            require(
                sum(matrix) == CROP and int(x["truth"]) == sum(matrix[2:]), "Reference mismatch"
            )
            row = partition(*matrix)
            require(
                math.isclose(row["iou"], float(x["ec_iou"]), abs_tol=1e-8)
                and math.isclose(row["error_pp"], float(x["error_pp"]), abs_tol=1e-7)
                and row["miss"] == int(x["miss"]),
                "Score mismatch",
            )
            observations.append(
                {
                    "image": int(x["image_id"]),
                    "seed": int(x["seed"]),
                    "side": int(x["train"]),
                    "specimen": x["sample"],
                    "roi": x["roi"],
                    "cohort": x["cohort"],
                    "detector": x["detector"],
                    "dwell": x["dwell"],
                    "view": x["view"],
                    "truth": int(x["truth"]),
                    **row,
                }
            )
    ids = {r["image"] for r in observations}
    require(
        len(ids) == 774
        and len(observations) == 774 * 3 * 4
        and {(r["image"], r["seed"], r["side"]) for r in observations}
        == set(itertools.product(ids, REPETITIONS, SIDES))
        and len(
            {
                (
                    r["image"],
                    r["specimen"],
                    r["roi"],
                    r["truth"],
                    r["detector"],
                    r["dwell"],
                    r["cohort"],
                )
                for r in observations
            }
        )
        == 774
        and len({(r["roi"], r["truth"]) for r in observations}) == 12,
        "Unpaired held-out data",
    )
    return observations


def aggregate(rows: list[Row], seed: int, region: str) -> Row:
    """Average conditions within a field, then give fields and seeds equal weight."""
    selected = defaultdict(list)
    for r in rows:
        if (seed == 0 or seed == r["seed"]) and region in {"macro", r["specimen"], r["roi"]}:
            selected[r["roi"], r["seed"]].append(r)
    count = sum(map(len, selected.values()))
    require(count > 0, "Missing field")
    avg = {k: fmean(fmean(x[k] for x in group) for group in selected.values()) for k in MEASURES}
    require(
        math.isclose(avg["error_pp"] + avg["cancelled_pp"], avg["changed_pp"], abs_tol=1e-12),
        "Group identity",
    )
    return {
        "region": region,
        "seed": seed,
        "frames": len({r["image"] for g in selected.values() for r in g}),
        "rows": count,
        "wrong": sum(r["miss"] for g in selected.values() for r in g),
        **avg,
    }


def run(folder: Path, out: Path) -> None:
    """Cross-check the archived scores, retain all exceptions and export exact reductions."""
    rows = _source(folder)
    compare = {
        (r["cohort"], r["view"], int(r["train"])): r
        for r in read_csv(folder / "dino.csv")
        if r["train"] == r["deploy"]
    }
    cohorts = {
        "all774": rows,
        "all136": [r for r in rows if r["detector"] == "BSE" and r["dwell"] == "low"],
        "starter": [r for r in rows if r["cohort"] == "starter" and r["view"] == "bse_low"],
        "additional": [r for r in rows if r["cohort"] == "additional" and r["view"] == "bse_low"],
    }
    by_group = []
    changes = []
    for cohort, group in cohorts.items():
        fields = sorted({r["roi"] for r in group})
        require(len(fields) == 12, "Missing reference")
        split = {side: [r for r in group if r["side"] == side] for side in SIDES}
        for seed, region in itertools.product((0, *REPETITIONS), ("macro", *SAMPLES, *fields)):
            values = {side: aggregate(part, seed, region) for side, part in split.items()}
            for side, q in values.items():
                if seed == 0 and region == "macro":
                    original = compare[cohort, "mixed" if cohort == "all774" else "bse_low", side]
                    require(
                        all(
                            math.isclose(q[a], float(original[b]), abs_tol=1e-7)
                            for a, b in (
                                ("error_pp", "mae_pp"),
                                ("iou", "ec_iou"),
                                ("miss", "miss_rate"),
                            )
                        ),
                        "Different weighting",
                    )
                by_group.append({"cohort": cohort, "side": side, **q})
            a, b = values[512], values[1024]
            changes.append(
                {
                    "cohort": cohort,
                    "seed": seed,
                    "region": region,
                    **{k: b[k] - a[k] for k in MEASURES},
                }
            )
    out.mkdir(exist_ok=False, parents=True)
    table(out / "grids.csv", by_group)
    table(out / "changes.csv", changes)
    dump(
        out / "manifest.json",
        {
            "sources": sha(folder / "pins.json"),
            "rows": len(rows),
            "max_abs_difference_pp": max(
                abs(r["changed_pp"] - r["cancelled_pp"] - r["error_pp"]) for r in changes
            ),
            "files": {f.name: sha(f) for f in out.glob("*.csv")},
        },
    )
    for r in changes:
        if r["seed"] == 0 and r["region"] == "macro":
            print(
                r["cohort"],
                "change in disagreement, cancellation, MAE",
                *[round(r[k], 6) for k in ("changed_pp", "cancelled_pp", "error_pp")],
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=PAPER / "study/scale-archive")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.archive, args.out)
