"""Compare repeat executions to the original 512 masks and the paired 256 fusion."""

from __future__ import annotations

import argparse
import itertools
from collections import Counter
from math import factorial, prod
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from common import DATA, PAPER, SAMPLES, read_csv, read_json, require, table
from field_replay import Dataset
from scale_calibration import CFG, ROOT
from scale_map import SEEDS, TOLERANCE
from scale_score import evaluate, score_one

Row = dict[str, Any]


def distribution(values: list[float]) -> list[tuple[float, int]]:
    """Compress all ordered resamples of a specimen into multisets and multiplicities."""
    n = len(values)
    require(1 <= n <= 4, "Expected at most four fields per specimen")
    result = []
    for group in itertools.combinations_with_replacement(range(n), n):
        count = factorial(n) // prod(factorial(k) for k in Counter(group).values())
        result.append((fmean(values[j] for j in group), count))
    return result


def paired_interval(specimens: list[list[float]]) -> tuple[float, float, int]:
    """Get exact percentiles when sampling paired field differences within each specimen.

    Args:
        specimens: One difference per field. Repetitions on a field are never new draws.

    Returns:
        The 2.5th and 97.5th empirical percentiles and number of ordered resamples.
        These limits condition on the observed specimens.
    """
    require(1 <= len(specimens) <= 3, "Expected one to three specimens")
    combinations = itertools.product(*(distribution(values) for values in specimens))
    ordered = sorted(
        (fmean(x[0] for x in group), prod(x[1] for x in group)) for group in combinations
    )
    cumulative = np.cumsum([count for _, count in ordered])
    n = int(cumulative[-1])
    require(n == prod(len(group) ** len(group) for group in specimens), "Lost draws")
    lo, hi = np.searchsorted(cumulative, np.array([0.025, 0.975]) * n)
    return ordered[lo][0], ordered[hi][0], n


def summarize(rows: list[Row]) -> Row:
    """Summarise the twelve paired errors for one execution and seed or ensemble.

    Args:
        rows: Four starter fields per specimen, each with a paired difference in pp.

    Returns:
        Errors, within-specimen resampling limits and agreement with the first execution.

    Raises:
        ValueError: A specimen or field is missing or duplicated.
    """
    strata = [[r["difference_pp"] for r in rows if r["specimen"] == name] for name in SAMPLES]
    require(
        len({r["case"] for r in rows}) == len(rows) == 12 and all(len(g) == 4 for g in strata),
        "Need the same four areas of each specimen",
    )
    low, high, n = paired_interval(strata)
    return {
        "mae_512": fmean(r["error_512"] for r in rows),
        "mae_fusion": fmean(r["error_fusion"] for r in rows),
        "difference_pp": fmean(r["difference_pp"] for r in rows),
        **{name: fmean(v) for name, v in zip(SAMPLES, strata, strict=True)},
        "paired_low": low,
        "paired_high": high,
        "draws": n,
        "better": sum(r["difference_pp"] < 0 for r in rows),
        "worse": sum(r["difference_pp"] > 0 for r in rows),
        "worst_512": max(r["error_512"] for r in rows),
        "miss_512": sum(r["error_512"] > TOLERANCE for r in rows),
        "miss_fusion": sum(r["error_fusion"] > TOLERANCE for r in rows),
        "iou_512": fmean(r["iou_512"] for r in rows),
        "iou_fusion": fmean(r["iou_fusion"] for r in rows),
        "same_mask": sum(r["same_mask"] for r in rows),
        "same_fraction": sum(r["same_fraction"] for r in rows),
    }


def pairs(run: int, observations: list[Row], book: dict[tuple[str, int, str], Row]) -> list[Row]:
    """Pair a 512 execution with the original 256 fusion at the same seed.

    Args:
        run: Execution number, starting at one for the original fits.
        observations: Single-image measurements for the current execution.
        book: Original measurements indexed by case, seed and policy.

    Returns:
        Per-field changes in mask, area and measurement error.

    Raises:
        ValueError: The readings do not share the first exposure and reference area.
    """
    rows = []
    for r in observations:
        case, seed = r["case"], r["seed"]
        first, fusion = (book[case, seed, name] for name in ("low_512", "both_256"))
        require(
            r["policy"] == "low_512"
            and r["image_ids"] == first["image_ids"] == fusion["image_ids"][:1]
            and r["reference_fraction"]
            == first["reference_fraction"]
            == fusion["reference_fraction"],
            "Different measurements in the pair",
        )
        rows.append(
            {
                "execution": run,
                "case": case,
                "seed": seed,
                "specimen": r["specimen"],
                "area_pct": 100 * r["prediction_fraction"],
                "area_change_pp": 100 * (r["prediction_fraction"] - first["prediction_fraction"]),
                "error_512": r["error_pp"],
                "error_fusion": fusion["error_pp"],
                "difference_pp": r["error_pp"] - fusion["error_pp"],
                "iou_512": r["iou"],
                "iou_fusion": fusion["iou"],
                "same_mask": r["mask"] == first["mask"],
                "same_fraction": r["prediction_fraction"] == first["prediction_fraction"],
            }
        )
    return rows


def score(root: Path, base: Path, out: Path) -> None:
    """Rescore repeated fits against the original references and compare the executions.

    Args:
        root: Numbered repetitions with fit records and prediction logs.
        base: First execution containing the starter decision ledger.
        out: New directory for fit, field and summary tables.

    Raises:
        ValueError: A seed, field, prediction or reference fails the pairing checks.
    """
    events = {e["identifier"]: e for e in read_json(DATA / "episodes.json") if e["standard"]}
    starter = Dataset(DATA / "starter")
    original, _, _, _ = evaluate(base / "ledger-starter")
    book = {(r["case"], r["seed"], r["policy"]): r for r in original}
    cases = pairs(1, [r for r in original if r["policy"] == "low_512"], book)
    fits: list[Row] = []
    for run in range(2, 2 + CFG["reruns"]):
        folder = root / str(run)
        fits.extend({"execution": run, **r} for r in read_csv(folder / "fits.csv"))
        log = folder / "predictions"
        rows = read_json(log / "decisions.json")
        expected = set(itertools.product(events, [0, *SEEDS]))
        require(
            {(r["case"], r["seed"]) for r in rows} == expected and len(rows) == len(expected),
            "Incomplete 512 run",
        )
        for r in rows:
            e = events[r["case"]]
            score_one(log, r, e, starter.label(e["roi"]))
        cases.extend(pairs(run, rows, book))
    summaries = [
        {
            "execution": run,
            "seed": seed,
            **summarize([r for r in cases if r["execution"] == run and r["seed"] == seed]),
        }
        for run in range(1, 2 + CFG["reruns"])
        for seed in [0, *SEEDS]
    ]
    out.mkdir(parents=True, exist_ok=False)
    table(out / "fits.csv", fits)
    table(out / "fields.csv", cases)
    table(out / "metrics.csv", summaries)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=PAPER / "runs/scale-repeat-v1")
    cli.add_argument("--base", type=Path, default=PAPER / "runs/scale-v1")
    cli.add_argument("--out", type=Path, default=ROOT / "repeats")
    args = cli.parse_args()
    score(args.root, args.base, args.out)
