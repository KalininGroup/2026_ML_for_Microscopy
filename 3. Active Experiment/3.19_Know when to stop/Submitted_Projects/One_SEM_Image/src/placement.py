"""Exact placement, fixed-coverage rankings and reference sensitivity."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean
from typing import Any

from common import SAMPLES, require
from controller import CAPS, TOLERANCE
from random_control import random_summary

Row = dict[str, Any]


def per_assignment(reports: list[Row], keep: int) -> Row:
    """Rank the terminal risks without using errors and aggregate the retained cases."""
    require(
        len(reports) == 4 and len({r["roi"] for r in reports}) == 4 and 1 <= keep <= 4,
        "Bad coverage",
    )
    ranked = sorted(reports, key=lambda r: (r["risk_pp"], r["roi"]))
    selected = ranked[:keep]
    tied = keep < 4 and ranked[keep]["risk_pp"] == ranked[keep - 1]["risk_pp"]
    count = sum(r["error_pp"] > TOLERANCE for r in selected)
    return {
        "mae_pp": fmean(r["error_pp"] for r in selected),
        "iou": fmean(r["iou"] for r in selected),
        "wrong_all": count / 4,
        "wrong_accepted": count / keep,
        "cutoff_tie": tied,
        "expenditure": math.fsum(r["cost_proxy"] for r in reports),
        "accepted_ids": ",".join(r["roi"] for r in selected),
    }


def _row_group(rows: list[Row], cap: float, specimen: str) -> dict[int, list[Row]]:
    """Collect all distinct assignments and confirm equal costs and view sequences."""
    groups: dict[int, list[Row]] = defaultdict(list)
    for r in rows:
        if r["incremental_cap"] == cap and r["specimen"] == specimen:
            groups[r["assignment"]].append(r)
    require(set(groups) == set(range(len(groups))) and len(groups) > 0, "Missing placement")
    original = groups[0]
    signatures = set()
    for reports in groups.values():
        require(
            sorted(r["requested"] for r in reports) == sorted(r["requested"] for r in original),
            "Changed view sequence",
        )
        require(
            math.isclose(
                math.fsum(r["cost_proxy"] for r in reports),
                math.fsum(r["cost_proxy"] for r in original),
                rel_tol=1e-14,
            ),
            "Unequal dwell",
        )
        signatures.add(tuple(sorted((r["roi"], r["requested"]) for r in reports)))
    require(len(signatures) == len(groups), "Repeated placement")
    return groups


def pointwise_minimum_gain(
    a: float, alternatives: list[float], truth: float, epsilon_pp: float
) -> float:
    """Exact worst mean gain for a common perturbed reference on this field.

    All inputs except epsilon are fractions. Over the allowed interval the
    difference of piecewise-linear absolute losses attains its minimum at one
    of the two ends or a knot. The same perturbed truth serves every assignment.
    """
    require(epsilon_pp >= 0 and 0 <= truth <= 1 and bool(alternatives), "Invalid interval")
    lo = max(0.0, truth - epsilon_pp / 100)
    hi = min(1.0, truth + epsilon_pp / 100)
    candidates = [lo, hi] + [v for v in [a, *alternatives] if lo <= v <= hi]
    return 100 * min(fmean(abs(b - y) for b in alternatives) - abs(a - y) for y in candidates)


def evaluate(rows: list[Row]) -> tuple[list[Row], list[Row], list[Row]]:
    """Compare adaptive, uniform, initial-risk and label-informed assignments.

    Returns:
        Assignment scores, exact distributions and worst paired gains for the
        declared 0 to 3 pp shifts of the common field reference.
    """
    assignment_scores = []
    distributions: list[Row] = []
    bounds = []
    for cap in CAPS:
        all_groups = {s: _row_group(rows, cap, s) for s in SAMPLES}
        for keep in (1, 2, 3, 4):
            scores = []
            for specimen, by_id in all_groups.items():
                current = []
                for index, reports in by_id.items():
                    priority = math.fsum(
                        r["low_risk_score_pp"] * (r["cost_proxy"] / 1024**2 - r["initial_us"])
                        for r in reports
                    )
                    record = {
                        "cap": cap,
                        "keep": keep,
                        "specimen": specimen,
                        "assignment": index,
                        "priority": priority,
                        **per_assignment(reports, keep),
                    }
                    current.append(record)
                    assignment_scores.append(record)
                scores.append(sorted(current, key=lambda r: r["assignment"]))
            for metric in ("mae_pp", "iou", "wrong_all", "wrong_accepted"):
                higher = metric == "iou"
                actual = fmean(fold[0][metric] for fold in scores)
                uniform = [[a[metric] for a in fold] for fold in scores]
                high_risk = []
                for fold in scores:
                    top = max(v["priority"] for v in fold)
                    high_risk.append(
                        [
                            v[metric]
                            for v in fold
                            if math.isclose(v["priority"], top, abs_tol=1e-12, rel_tol=1e-14)
                        ]
                    )
                for policy, candidates in (("uniform", uniform), ("initial_risk", high_risk)):
                    distribution = random_summary(candidates, actual, higher_is_better=higher)
                    require(distribution["mean"] is not None, "Undefined forced placement")
                    mean = float(distribution["mean"] or 0.0)
                    distributions.append(
                        {
                            "cap": cap,
                            "keep": keep,
                            "metric": metric,
                            "comparator": policy,
                            "adaptive": actual,
                            "gain": (actual - mean if higher else mean - actual),
                            **distribution,
                        }
                    )
        for specimen, by_id in all_groups.items():
            for row in by_id[0]:
                other = [
                    r["prediction_fraction"]
                    for group in by_id.values()
                    for r in group
                    if row["roi"] == r["roi"]
                ]
                for epsilon in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0):
                    gain = pointwise_minimum_gain(
                        row["prediction_fraction"], other, row["reference_fraction"], epsilon
                    )
                    bounds.append(
                        {
                            "cap": cap,
                            "specimen": specimen,
                            "roi": row["roi"],
                            "epsilon_pp": epsilon,
                            "min_gain_pp": gain,
                        }
                    )
        recorded = [r["min_gain_pp"] for r in bounds if r["cap"] == cap and r["epsilon_pp"] == 0.0]
        unperturbed = next(
            r["gain"]
            for r in distributions
            if r["cap"] == cap
            and r["metric"] == "mae_pp"
            and r["keep"] == 4
            and r["comparator"] == "uniform"
        )
        require(
            math.isclose(fmean(recorded), unperturbed, abs_tol=1e-10), "Gain bound does not close"
        )
    return assignment_scores, distributions, bounds
