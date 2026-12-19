"""Keep the paid images fixed while changing only the network that reads them."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import Any

from common import PAPER, read_csv, read_json, require, table
from scale_calibration import CFG
from scale_long_readout import performance
from scale_map import CELLS, SEEDS
from scale_native_score import SIDES

Row = dict[str, Any]
Record = dict[str, str]
SCHEDULES = ("trained", "alert", "batch")


def requests(directory: Path) -> dict[tuple[str, str], Record]:
    """Recover purchases, alternative exposures and reporting choices before scoring.

    Args:
        directory: The follow-up directory containing the earlier 512 decisions.

    Returns:
        One request per policy and field at each available setting.
    """
    rules = read_json(directory / "calibration/rules.json")
    records = []
    for row in read_csv(directory / "decisions/fields.csv"):
        if (
            row["policy"] not in ("trained", "alert")
            or float(row["tolerance"]) != CFG["tolerance_pp"]
        ):
            continue
        paid = (
            rules[row["fold"]]["starter"]["range"]["paid"] if row["policy"] == "trained" else "se"
        )
        require(paid == row["second"], "Changed detector choice")
        ids = row["first_id"] + (";" + row["paid_id"] if row["buy"] == "True" else "")
        records.append({**row, "second": "se_only" if paid == "se" else paid, "image_ids": ids})

    # All individual checkpoints inherit the ensemble's original selections.
    for row in read_csv(directory / "long/fields.csv"):
        if (row["policy"], int(row["side"]), int(row["seed"])) != ("net", 512, 0):
            continue
        if int(row["budget"]) in (-1, CFG["primary_long"]):
            records.append({**row, "policy": "batch", "second": "long"})

    result = {(row["case"], row["policy"]): row for row in records}
    require(len(result) == len(records), "Duplicate acquisition decision")
    return result


def same_images(request: Record, first: Record, paid: Record) -> Row:
    """Attach the paid and unpaid alternatives to one already fixed request.

    Args:
        request: Previous choice including the images and price.
        first: Short BSE measurement with the new model.
        paid: Alternative from that model on the available second exposure.

    Returns:
        Paired outcomes for equal-cost enumeration. No acceptance rule is transferred.
    """
    for key in ("case", "roi", "sem", "voltage", "specimen"):
        require(request[key] == first[key] == paid[key], "Mixed acquisitions")
    require(request["buy"] in ("True", "False"), "Unknown action")
    buy = request["buy"] == "True"
    chosen = paid if buy else first
    require(
        first["image_ids"] == paid["image_ids"].split(";")[0]
        and request["image_ids"] == chosen["image_ids"],
        "Changed acquisition list",
    )
    low, extra = float(request["initial_us"]), float(request["extra_us"])
    for row, cost in ((first, low), (paid, low + extra)):
        require(math.isclose(float(row["cost_proxy"]) / CELLS, cost), "Changed dwell")
    return {
        "case": first["case"],
        "roi": first["roi"],
        "sem": first["sem"],
        "voltage": first["voltage"],
        "specimen": first["specimen"],
        "initial_us": low,
        "extra_us": extra,
        "buy": buy,
        "images": chosen["image_ids"],
        "reading": chosen["policy"],
        "error": (float(first["error_pp"]), float(paid["error_pp"])),
        "iou": (float(first["iou"]), float(paid["iou"])),
        "final_error_pp": float(chosen["error_pp"]),
    }


def omissions(rows: list[Record], *, starter: bool) -> list[Row]:
    """Remove whole fields, specimens and settings, then recalculate the fixed-policy means.

    Args:
        rows: Short or long BSE records from one ensemble and one cohort.
        starter: Give specimens equal weight on the challenge and fields elsewhere.

    Returns:
        One record per omission, plus the complete cohort for comparison.
    """
    groups = ("roi", "specimen") if starter else ("roi", "specimen", "setting")
    result = []
    for key in ("all", *groups):
        labels = [
            r["sem"] + "/" + r["voltage"] if key == "setting" else r.get(key, "") for r in rows
        ]
        for label in sorted(set(labels)):
            values = defaultdict(list)
            errors = []
            for row, tag in zip(rows, labels, strict=True):
                if key != "all" and label == tag:
                    continue
                error = float(row["error_pp"])
                values[row["specimen" if starter else "roi"]].append(error)
                errors.append(error)
            result.append(
                {
                    "omit": key,
                    "excluded": label,
                    "attempts": len(errors),
                    "mae": fmean(fmean(group) for group in values.values()),
                    "wrong": sum(e > CFG["tolerance_pp"] for e in errors),
                }
            )
    return result


def pooling(first: list[Record], second: list[Record]) -> Row:
    """Compare changes for three individual fits with their probability average.

    Args:
        first: Short BSE measurements, ensemble first and then one row per seed.
        second: Matched measurements after acquiring the additional image.

    Returns:
        Counts of strict improvements and deteriorations, signed pooled errors
        and the separate mean of the three hard-mask fractions relative to truth.
    """
    for rows in (first, second):
        require(
            [int(r["seed"]) for r in rows] == [0, *SEEDS]
            and all(r["case"] == first[0]["case"] for r in rows),
            "Paired fits expected",
        )
    pairs = list(zip(first[1:], second[1:], strict=True))
    a, b = first[0], second[0]
    return {
        "cohort": a["cohort"],
        "case": a["case"],
        "initial": a["policy"],
        "paid": b["policy"],
        "better_area": sum(float(x["error_pp"]) > float(y["error_pp"]) for x, y in pairs),
        "worse_area": sum(float(x["error_pp"]) < float(y["error_pp"]) for x, y in pairs),
        "better_iou": sum(float(x["iou"]) < float(y["iou"]) for x, y in pairs),
        "pooled_first_pp": float(a["signed_pp"]),
        "pooled_final_pp": float(b["signed_pp"]),
        "mean_first_pp": fmean(float(x["signed_pp"]) for x, _ in pairs),
        "mean_final_pp": fmean(float(y["signed_pp"]) for _, y in pairs),
        "pooled_iou_change": float(b["iou"]) - float(a["iou"]),
    }


def run(study: Path, out: Path) -> None:
    """Score the original acquisitions at both grids without changing any order.

    Args:
        study: Directory containing the previous requests and new grid measurements.
        out: New directory for paired scores, omissions and effects of pooling the masks.

    Raises:
        ValueError: A comparison changes a paid image, omits a field or mixes model fits.
    """
    actions = requests(study / "follow-up")
    fields = read_csv(study / "native-v1/fields.csv")
    lookup = {(r["case"], r["policy"], int(r["seed"])): r for r in fields}
    cases = {r["case"]: r["cohort"] for r in fields}
    require(
        len(fields) == len(lookup) and actions.keys() == set(product(cases, SCHEDULES)),
        "Unpaired rows",
    )
    totals: list[Row] = []
    changes: list[Row] = []
    reports: list[Row] = []
    for cohort, side in product(("starter", "stress"), SIDES):
        starter = cohort == "starter"
        selection = sorted(case for case, group in cases.items() if group == cohort)
        require(len(selection) == (12 if starter else 121), "Missing observations")
        for reader in ("low", "long"):
            ensemble = [lookup[k, f"{reader}_{side}", 0] for k in selection]
            changes.extend(
                {"cohort": cohort, "side": side, "reader": reader, **item}
                for item in omissions(ensemble, starter=starter)
            )
        for rule, seed in product(SCHEDULES, (0, *SEEDS)):
            group = {"cohort": cohort, "side": side, "rule": rule, "seed": seed}
            readings = []
            for case in selection:
                choice = actions[case, rule]
                first = lookup[case, f"low_{side}", seed]
                paid = lookup[case, f"{choice['second']}_{side}", seed]
                row = same_images(choice, first, paid)
                readings.append(row)
                if seed == 0:
                    reports.append(
                        {
                            **group,
                            "case": case,
                            "buy": row["buy"],
                            "images": row["images"],
                            "reading": row["reading"],
                            "first_pp": row["error"][0],
                            "final_pp": row["final_error_pp"],
                            "iou": row["iou"][int(row["buy"])],
                        }
                    )
            totals.append({**group, **performance(readings, starter=starter, match_kind=False)})
    out.mkdir(parents=True, exist_ok=False)
    table(out / "metrics.csv", totals)
    table(out / "fields.csv", reports)
    table(out / "omissions.csv", changes)
    comparisons = [
        pooling(
            [lookup[k, f"low_{side}", s] for s in (0, *SEEDS)],
            [lookup[k, f"{reader}_{side}", s] for s in (0, *SEEDS)],
        )
        for k, side, reader in product(sorted(cases), SIDES, ("se_only", "both", "long"))
    ]
    table(out / "pooling.csv", comparisons)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    run(PAPER / "study", cli.parse_args().out)
