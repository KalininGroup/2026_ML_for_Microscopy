"""Check fresh predictions against the independent, archived experiment tables."""

from itertools import combinations
from statistics import mean

import numpy as np

from .dataset import SE, SIZE, crop, fields, locations, scan_id
from .figure2 import reproduce as reproduce_figure2
from .files import REFERENCE, check, checked, read_json, rows, write_csv, write_json
from .readouts import TOL
from .schedules import compare_schedules
from .scoring import position, target_layer
from .uncertainty import forecasts


def compare_decisions(output, outcomes, full):
    """Report differences by field. Mask checks use the original packed-bit digests."""
    recorded = rows(REFERENCE / "decisions.csv")
    expected = {
        (position(r), r["method"]): r
        for r in recorded
        if full or r["panel"] == "centre"
    }
    check(
        len(expected) == len(outcomes) == (2088 if full else 72),
        "Incomplete decision set",
    )
    differences = []
    for result in outcomes:
        key = position(result), result["method"]
        saved = expected.pop(key)
        for k in (
            "estimate",
            "reference",
            "accepted",
            "views",
            "cost",
            "encodes",
            "steps",
            "mask_sha256",
            "iou",
        ):
            if saved[k] == "":
                continue
            if k in ("estimate", "reference", "cost", "iou"):
                same = abs(float(saved[k]) - result[k]) <= 1e-10
            else:
                same = saved[k] == str(result[k])
            if not same:
                differences.append(
                    {
                        "scan": result["scan"],
                        "panel": result["panel"],
                        "window": result["window"],
                        "method": result["method"],
                        "column": k,
                        "expected": saved[k],
                        "actual": result[k],
                    }
                )
    if differences:
        write_csv(output / "differences.csv", differences)
        raise ValueError(
            f"{len(differences)} differences from archived decisions. See {output / 'differences.csv'}"
        )
    check(not expected, "Missing archived decisions")
    return len(outcomes)


def outlines(output, outcomes, full):
    """Reconstruct the original occupancy outlines on the SE branch at fixed area."""
    previous = {position(r): r for r in rows(REFERENCE / "previous_masks.csv")}
    occupancy = {position(r): r for r in outcomes if r["method"] == "dinov2"}
    pairs = []
    for r in outcomes:
        key = position(r)
        if r["method"] != "unified" or key not in previous:
            continue
        old = occupancy[key] if r["views"].endswith("+" + SE) else r
        recorded = previous[key]
        check(
            old["mask_sha256"] == recorded["mask_sha256"]
            and abs(old["iou"] - float(recorded["iou"])) < 1e-10,
            f"Original mask mismatch at {key}",
        )
        changed = old["mask_sha256"] != r["mask_sha256"]
        if changed:
            check(
                old["estimate"] == r["estimate"]
                and old["mask_fraction"] == r["mask_fraction"],
                f"Area changed at {key}",
            )
            check(old["iou"] < r["iou"], f"Expected higher overlap at {key}")
        pairs.append(
            {
                "scan": r["scan"],
                "panel": r["panel"],
                "window": r["window"],
                "changed": int(changed),
                "accepted": r["accepted"],
                "previous_iou": old["iou"],
                "current_iou": r["iou"],
            }
        )
    count = sum(p["changed"] for p in pairs)
    check(
        (len(pairs), count) == ((396, 30) if full else (12, 2)),
        "Unexpected mask changes",
    )
    write_csv(output / "outlines.csv", pairs)
    with np.load(output / "masks.npz", allow_pickle=False) as masks:
        centre = {r["method"]: r for r in outcomes if position(r) == (708, "centre", 0)}
        region = next(r for r in fields() if scan_id(r) == 708)
        site = next(p for p in locations(region) if p["panel"] == "centre")
        target = crop(target_layer(region), site)
        for method, expected in (("dinov2", 65967), ("unified", 36223)):
            mask = np.unpackbits(masks[centre[method]["mask_sha256"]]).reshape(
                SIZE, SIZE
            )
            check(
                mask.sum() == 262656 and np.count_nonzero(mask != target) == expected,
                "708 outline",
            )
    return {
        "compared": len(pairs),
        "changed": count,
        "previous_iou": mean(p["previous_iou"] for p in pairs),
        "current_iou": mean(p["current_iou"] for p in pairs),
    }


def centre_controls(outcomes):
    """Recount the recorded starter and enumerate the 15 equally priced SE pairs."""
    centres = [
        r for r in outcomes if r["panel"] == "centre" and r["method"] == "unified"
    ]
    by_scan = {r["scan"]: r for r in centres}
    baselines = rows(REFERENCE / "starter.csv")
    check(len(baselines) == 48, "Starter inventory")
    for row in baselines:
        current = by_scan[int(row["scan"])]
        estimate = float(row["estimate"])
        error = 100 * abs(current["reference"] - estimate)
        check(
            abs(error - float(row["error_pp"])) < 1e-8
            and int(row["wrong"]) == (error > TOL),
            "Starter error",
        )
        if row["method"] == "training_mean":
            donors = [
                r["reference"] for r in centres if r["specimen"] != current["specimen"]
            ]
            check(len(donors) == 8 and mean(donors) == estimate, "Training mean")
    needs_se = {r["scan"] for r in centres if r["views"].endswith("+" + SE)}
    check(needs_se == {636, 708}, "Unexpected centre checks")
    eligible = [
        r["scan"]
        for r in outcomes
        if r["method"] == "quick_cap" and r["panel"] == "centre" and r["cost"] == 0.3
    ]
    counts = [12 - len(needs_se - set(pair)) for pair in combinations(eligible, 2)]
    check(len(counts) == 15, "Centre allocation count")
    return {
        "random_se_reports": mean(counts),
        "starter_mae_pp": {
            method: mean(
                float(r["error_pp"]) for r in baselines if r["method"] == method
            )
            for method in sorted({r["method"] for r in baselines})
        },
    }


def shift_checks(output, outcomes):
    """Compare common reports and recount the paper's separate diagnostic studies."""
    current = {position(r): r for r in outcomes if r["method"] == "unified"}
    common = []
    for row in rows(REFERENCE / "previous_shifts.csv"):
        r = current[position(row)]
        if int(row["accepted"]) and r["accepted"]:
            previous_error = 100 * abs(float(row["estimate"]) - r["reference"])
            common.append(
                {
                    "scan": r["scan"],
                    "window": r["window"],
                    "previous_pp": previous_error,
                    "current_pp": r["error_pp"],
                }
            )
    check(len(common) == 65, "Common reports")
    write_csv(output / "common_reports.csv", common)
    saved_intervals = {
        (int(r["scan"]), int(r["window"])): r for r in rows(REFERENCE / "intervals.csv")
    }
    intervals = list(forecasts(rows(output / "trace.csv")))
    for row in intervals:
        key = row["scan"], row["window"]
        saved = saved_intervals.pop(key)
        actual = current[row["scan"], "shift2", row["window"]]
        row["hit"] = int(
            row["lower_pct"] <= 100 * actual["reference"] <= row["upper_pct"]
        )
        check(
            abs(float(saved["risk"]) - row["risk"]) < 1e-7
            and abs(float(saved["width"]) - (row["upper_pct"] - row["lower_pct"]))
            < 1e-7
            and int(saved["interval_hit"]) == row["hit"],
            f"Interval record mismatch at {key}",
        )
    write_csv(output / "intervals.csv", intervals)
    hits = sum(r["hit"] for r in intervals)
    failed = sorted(
        {
            int(r["scan"])
            for r in rows(REFERENCE / "alignment.csv")
            if r["status"] != "pass"
        }
    )
    check(len(intervals) == 96 and hits == 82 and len(failed) == 5, "Secondary checks")
    return {
        "common_reports": len(common),
        "previous_mae_pp": mean(r["previous_pp"] for r in common),
        "revised_mae_pp": mean(r["current_pp"] for r in common),
        "interval_hits": hits,
        "failed_alignment": failed,
    }


def verify(output, outcomes, full):
    for name, digest in read_json(REFERENCE / "checksums.json").items():
        checked(REFERENCE / name, digest)
    count = compare_decisions(output, outcomes, full)
    result = {
        "decisions": count,
        "masks": outlines(output, outcomes, full),
        "centres": centre_controls(outcomes),
    }
    if full:
        result["shifts"] = shift_checks(output, outcomes)
        schedules = compare_schedules(output, outcomes)
        expected = {r["method"]: r for r in rows(REFERENCE / "schedules.csv")}
        for row in schedules:
            name = row["method"]
            saved = expected.pop("shared" if name == "unified" else name)
            for k, value in row.items():
                if k != "method":
                    check(
                        abs(float(saved[k]) - value) < 1e-8,
                        f"Schedule mismatch for {name}, {k}",
                    )
        check(not expected, "Missing schedules")
        write_csv(output / "schedules.csv", schedules)
        result["schedules"] = len(schedules)
        result["figure2"] = reproduce_figure2(output, outcomes)
    write_json(output / "verified.json", result)
    print(
        f"Verified {count:,} decisions and {result['masks']['compared']} paired outlines."
    )
    return result
