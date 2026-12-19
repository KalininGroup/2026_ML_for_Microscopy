"""Estimate reporting error and learn the extra-view decision within each training pair."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any

from common import DATA, PAPER, dump, read_csv, read_json, require, samples, table
from field_replay import Dataset
from scale_map import CELLS
from scale_weight import BANK, decision
from scale_weight_pick import check_bank
from stop import reason

if TYPE_CHECKING:
    import numpy as np

CFG = read_json(PAPER / "configs/follow-up.json")
ROOT = PAPER / "study/follow-up"
Row = dict[str, Any]


def reciprocal(data: Path, fold: str, rows: list[Row], codes: np.ndarray) -> list[Row]:
    """Read labels only from the training pair and join reciprocal model responses.

    Args:
        data: Coarse predictions on other specimens' short BSE images.
        fold: The two permitted training specimen numbers.
        rows: Detector bank index, with specimen and source image IDs.
        codes: Paired detector predictions at the original 512 threshold.

    Returns:
        One calibration row per donor image pair. Areas are percentages.

    Raises:
        ValueError: A donor belongs to the test specimen or its own training data.
    """
    allowed = samples(fold)
    source = {e["identifier"]: e for e in read_json(DATA / "episodes.json")}
    coarse = {(v["train"], v["case"]): v for v in read_csv(data)}
    targets = Dataset(DATA / "starter")
    result = []
    for r in rows:
        if r["fold"] != fold or r["train"] == fold:
            continue
        case = r["case"]
        e = source[case]
        partner = coarse[r["train"], case]
        require(
            e["specimen"] in allowed
            and samples(r["train"]) == allowed - {e["specimen"]}
            and int(partner["bse_id"]) == e["views"]["bse_low"]["file_id"],
            "Mismatched donor or training specimen",
        )
        result.append(
            {
                "fold": fold,
                "train": r["train"],
                "specimen": e["specimen"],
                "case": case,
                "roi": e["roi"],
                "ids": r["images"],
                "sem": e["sem"],
                "voltage": e["voltage"],
                "starter": e["standard"],
                "extra_us": float(e["views"]["se_low"]["dwell_s"]) * 1e6,
                "truth": 100 * float(targets.label(e["roi"]).mean()),
                "coarse": 100 * int(partner["pixels"]) / CELLS,
                **{
                    name: 100 * float(decision(codes[r["index"]], weight).mean())
                    for name, weight in CFG["readers"].items()
                },
            }
        )
    return result


def error_summary(errors: list[float]) -> Row:
    """Describe absolute errors of a fixed reader without assuming independent fields."""
    ordered = sorted(errors)
    n = len(ordered)
    return {
        "median_pp": median(ordered),
        "max_pp": ordered[-1],
        "radii_pp": [ordered[min(n, math.ceil((n + 1) * q)) - 1] for q in CFG["reference_levels"]],
    }


def learn(rows: list[Row], *, use_range: bool) -> Row:
    """Choose one gap threshold and one paid reader on reciprocal predictions.

    Args:
        rows: Percentages on one field per training region at one setting.
        use_range: Whether a first reading outside the donor range also triggers SE.

    Returns:
        The complete decision rule and its empirical calibration loss.
    """
    t = CFG["tolerance_pp"]
    lower = max(0, min(r["truth"] for r in rows) - t) if use_range else 0
    upper = min(100, max(r["truth"] for r in rows) + t) if use_range else 100
    gaps = {abs(r["low"] - r["coarse"]) for r in rows}
    choices = []
    for gap in sorted(gaps | {0, 2 * t, 100}):
        for reader in ("se", "both"):
            misses = buys = 0
            loss = 0.0
            for r in rows:
                trial = {"lower_pct": lower, "upper_pct": upper, "gap_pp": gap}
                buy = reason(r["low"], r["coarse"], trial) != "no alarm"
                error = abs(r[reader if buy else "low"] - r["truth"])
                buys += buy
                misses += error > t
                # Initial dwell is identical for every candidate on this panel.
                loss += error + CFG["price_pp_per_us"] * r["extra_us"] * buy
            choices.append((misses, loss, buys, -gap, reader != "se", reader))
    misses, loss, buys, negative, _, reader = min(choices)
    return {
        "lower_pct": lower,
        "upper_pct": upper,
        "gap_pp": -negative,
        "paid": reader,
        "donor_misses": misses,
        "donor_buys": buys,
        "donor_loss_pp": loss / len(rows),
    }


def estimate(fold: str, rows: list[Row]) -> Row:
    """Fit both purchase rules on reciprocal predictions at one imaging setting.

    Args:
        fold: The two training specimens, excluding the specimen to be measured.
        rows: One result per training field, predicted from the other specimen.

    Returns:
        Error summaries by reader and rules with and without the area check.

    Raises:
        ValueError: A field is repeated or the reciprocal split or setting is inconsistent.
    """
    require(
        len(samples(fold)) == 2
        and {r["specimen"] for r in rows} == samples(fold)
        and all(
            r["fold"] == fold and samples(r["train"]) == samples(fold) - {r["specimen"]}
            for r in rows
        )
        and len({r["roi"] for r in rows}) == len(rows)
        and len({(r["sem"], r["voltage"]) for r in rows}) == 1,
        "Expected two reciprocal training specimens and one observation per field",
    )
    return {
        "n": len(rows),
        "specimens": sorted(samples(fold)),
        "errors": {
            name: error_summary([abs(r[name] - r["truth"]) for r in rows])
            for name in CFG["readers"]
        },
        "range": learn(rows, use_range=True),
        "gap": learn(rows, use_range=False),
    }


def fit(data: Path, out: Path) -> None:
    """Export calibration inputs and fitted rules separately from test decisions.

    Args:
        data: Coarse BSE scores on fields predicted from the other training specimen.
        out: New directory for the eight-field starter rules and setting-specific rules.

    Raises:
        ValueError: The matched prediction bank or its training groups are incomplete.
    """
    rows, codes = check_bank(BANK)
    release: dict[str, Row] = {}
    membership = []
    for fold in sorted({r["fold"] for r in rows}):
        donors = reciprocal(data, fold, rows, codes)
        membership.extend(donors)
        starter = [r for r in donors if r["starter"]]
        require(len(starter) == 8, "Missing starter calibration field")
        by_setting = defaultdict(list)
        for r in donors:
            by_setting[f"{r['sem']}/{r['voltage']}"].append(r)
        release[fold] = {
            "starter": estimate(fold, starter),
            "settings": {
                key: estimate(fold, group)
                for key, group in sorted(by_setting.items())
                if {r["specimen"] for r in group} == samples(fold)
            },
        }
    require(len(membership) == 266, "Expected two reciprocal predictions for every case")
    out.mkdir(parents=True, exist_ok=False)
    table(out / "members.csv", membership)
    dump(out / "rules.json", release)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "donors.csv")
    cli.add_argument("--out", type=Path, default=ROOT / "calibration")
    args = cli.parse_args()
    fit(args.data, args.out)
