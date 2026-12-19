"""Measure one field or the twelve challenge fields with metered acquisition replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import stop
from common import DATA, PAPER, SAMPLES, read_json
from field_replay import Dataset, Replay, fold_id
from reliable_sem.core import iou
from scale_map import MapBank
from scale_pocket import _png
from scale_sentinel import RULES, measure
from scale_workflow import PIXELS

Row = dict[str, Any]
TRAINED = ("trained", "trained-selective", "trained-early")
POLICIES = (*TRAINED, *RULES)


def execute(
    data: Dataset, event: Row, rule: str, *, budget_us: float = math.inf
) -> tuple[Row, np.ndarray | None]:
    """Make one decision using only paid scans and the other two specimens' calibration.

    Args:
        data: Starter data. Only the image loader reaches the replay.
        event: Field identifier, specimen and acquisition settings.
        rule: Policy to use, with the original 512 model as the primary measurement.
        budget_us: Total dwell allowance for one registered pixel, including short BSE.

    Returns:
        The ordered decision trace and the reported binary mask, if any.
    """
    training = set(SAMPLES) - {event["specimen"]}
    fold = fold_id(training)
    donors = read_json(PAPER / "study/follow-up/calibration/rules.json")[fold]["starter"]
    if len(training) != 2 or donors["specimens"] != sorted(training):
        raise ValueError("Invalid training split")
    bank = MapBank(PAPER / "runs/scale-v1/maps" / fold, fold)

    def predict(image: np.ndarray, side: int) -> np.ndarray:
        """Return the three-fit average for the pixels just acquired."""
        return bank.get(image, side, side).probability

    stream = Replay(event, data.image, budget=budget_us * PIXELS)
    if rule in TRAINED:
        result = stop.measure(
            stream,
            predict,
            donors,
            limit_pp=None if rule == "trained" else 5.0,
            check_before_purchase=rule == "trained-early",
        )
    else:
        result = measure(stream, predict, rule, calibration=donors)
    out = {
        "case": event["identifier"],
        "sample": "starter",
        "field": event["roi"],
        "starter": True,
        "fold": fold,
        "specimen": event["specimen"],
        "ids": ";".join(str(event["views"][v]["file_id"]) for v in stream.requested),
        "fraction": result.fraction,
        **result.audit,
    }
    if result.mask is not None:
        out["mask_sha256"] = hashlib.sha256(np.packbits(result.mask).tobytes()).hexdigest()
    return out, result.mask


def run(
    rules: tuple[str, ...],
    case: str,
    out: Path | None,
    *,
    blind: bool,
    budget_us: float = math.inf,
) -> list[Row]:
    """Make all decisions before opening any reference masks.

    Args:
        rules: Policies to run, each starting with a fresh budget.
        case: Field name or identifier, or 'starter' for all twelve fields.
        out: Optional new output folder for masks and the decision trace.
        blind: Skip scoring and leave all ground truth hidden.
        budget_us: Total dwell limit in microseconds per registered pixel.

    Returns:
        One decision per requested policy and field, including withheld results.
    """
    data = Dataset(DATA / "starter")
    trials = [
        e
        for e in read_json(DATA / "episodes.json")
        if e["standard"] and case in ("all", "starter", e["roi"], e["identifier"])
    ]
    if not trials or not rules or any(rule not in POLICIES for rule in rules):
        raise ValueError("Unknown starter field or decision rule")
    first = max(float(e["views"]["bse_low"]["dwell_s"]) * 1e6 for e in trials)
    if math.isnan(budget_us) or first > budget_us + 1e-8 / PIXELS:
        raise ValueError(f"The first BSE image requires at least {first:g} us per pixel")
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)

    records = []
    for rule in rules:
        for event in trials:
            row, mask = execute(data, event, rule, budget_us=budget_us)
            if mask is not None and out is not None:
                name = f"{rule}-{event['views']['bse_low']['file_id']}.png"
                (out / name).write_bytes(_png(mask))
                row["mask_file"] = name
            records.append((row, mask))
    if not blind:
        for row, mask in records:
            ref = data.label(row["field"])
            row["reference"] = float(ref.mean())
            row["forced_error"] = 100 * abs(row["final512"] / ref.size - row["reference"])
            if mask is not None:
                row["iou"] = iou(mask, ref)
                row["wrong"] = row["forced_error"] > 5
    results = [r for r, _ in records]
    if out is not None:
        (out / "report.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return results


def display(rows: list[Row]) -> None:
    """Show price, ordered checks and measurement separately from the revealed error."""
    for rule in dict.fromkeys(r["rule"] for r in rows):
        selected = [r for r in rows if r["rule"] == rule]
        print(
            f"\n{rule.upper()}  Detector    512 %    256 %    Gap pp    Max pp   us/pixel   Action"
        )
        for r in selected:
            print(r["case"])
            for step in r["steps"]:
                coarse = step["coarse_pct"]
                gap = step["gap_pp"]
                second = f"{coarse:8.2f}" if coarse is not None else "      --"
                change = f"{gap:10.2f}" if gap is not None else "        --"
                print(
                    f"{step['view']:>18}{step['fine_pct']:9.2f}{second}{change}"
                    f"{step['donor_errors']['max_error_pp']:10.2f}"
                    f"{step['cumulative_us_per_pixel']:11.4f}   "
                    f"{step['action']} ({step['reason']})"
                )
                if "proposed_radius_pp" in step:
                    name = "SE" if step["proposed_reader"] == "se" else "BSE + SE"
                    print(
                        f"    {name} would have a radius of {step['proposed_radius_pp']:.2f} pp."
                        " No second image requested."
                    )
            if "wrong" in r:
                print(f"    Absolute error {r['forced_error']:.3f} pp. IoU {r['iou']:.4f}.")
        if len(selected) == 12:
            _summary("Starter", selected)


def _summary(title: str, rows: list[Row]) -> None:
    """Print the total dwell and pooled coverage alongside equal-field errors.

    Args:
        title: Name of the selected observation group.
        rows: Operator decisions, with error labels only if scoring was requested.
    """
    shown = [r for r in rows if r["issued"]]
    total = sum(r["dwell_us_per_pixel"] for r in rows)
    print(
        f"{title}. Reported {len(shown)}/{len(rows)}."
        f" SE requests {sum(r['purchased'] for r in rows)}."
        f" Total dwell {total:.6f} us/pixel, {total / len(rows):.4f} per attempt."
    )
    if shown and "wrong" in shown[0]:
        fields = sorted({r["field"] for r in shown})
        errors = [fmean(r["forced_error"] for r in shown if r["field"] == f) for f in fields]
        overlaps = [fmean(r["iou"] for r in shown if r["field"] == f) for f in fields]
        wrong = sum(r["wrong"] for r in shown)
        print(
            f"Equal-field MAE {fmean(errors):.4f} pp. Foreground IoU {fmean(overlaps):.5f}."
            f" Wrong stops {wrong}/{len(rows)} attempts, {wrong}/{len(shown)} reports."
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", default="starter", help="All starter fields or a single field name")
    cli.add_argument("--rule", choices=(*POLICIES, "all"), default="trained")
    cli.add_argument(
        "--budget-us", type=float, default=math.inf, help="Total dwell per pixel, including BSE"
    )
    cli.add_argument("--blind", action="store_true", help="Do not load the reference masks")
    cli.add_argument("--out", type=Path, help="New folder for masks and report.json")
    args = cli.parse_args()
    print("Measurements use saved predictions for each paid scan. A dash means a skipped grid.")
    print("Max is the largest of eight calibration errors. New errors can exceed it.")
    display(
        run(
            POLICIES if args.rule == "all" else (args.rule,),
            args.case,
            args.out,
            blind=args.blind,
            budget_us=args.budget_us,
        )
    )
