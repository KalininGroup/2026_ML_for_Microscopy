"""Compare decisions with random upgrades at the identical acquisition cost."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from decimal import Decimal
from typing import Any

import numpy as np
from common import require
from scale_score import allocations

Row = dict[str, Any]


def choices(rows: list[Row], *, match_kind: bool = False) -> list[list[tuple[int, ...]]]:
    """Enumerate equal-count, equal-bill choices within each specimen and setting.

    Args:
        rows: One row per field and setting. Positions refer to this list.
        match_kind: Also preserve the number of purchased overview fields.

    Returns:
        For each panel, all allowed tuples of upgraded row numbers.
    """
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["specimen"], row["sem"], row["voltage"]].append(index)
    result = []
    for group in groups.values():
        kinds = ["overview" if "_Overview_" in rows[i]["roi"] else "detail" for i in group]
        prices = [Decimal(str(rows[i]["extra_us"])) for i in group]
        paid = {j for j, i in enumerate(group) if rows[i]["buy"]}
        options = allocations(prices, kinds, paid, same_kind=match_kind)
        result.append([tuple(group[j] for j in c) for c in options])
    return result


def uniform_probabilities(size: int, options: list[list[tuple[int, ...]]]) -> np.ndarray:
    """Marginal purchase probabilities give the exact mean for additive outcomes."""
    prob = np.zeros(size)
    for group in options:
        for combination in group:
            prob[list(combination)] += 1 / len(group)
    return prob


def summaries(
    rows: list[Row],
    take: np.ndarray,
    *,
    tolerance: float,
    selective: str = "forced",
    starter: bool = False,
) -> Row:
    """Score one or many assignments of the observed purchases.

    Args:
        rows: Paired errors, IoUs, rejection flags and prices per field.
        take: Rows of assignments, columns of fields. Marginal probabilities
            suffice for additive outcomes when all fields are reported.
        tolerance: Largest acceptable absolute area error in percentage points.
        selective: Force reports, check every terminal image or only paid images.
        starter: Average conditional measurements over nonempty specimens as
            in the starter. For repeated settings give observed fields equal weight.

    Returns:
        Vectors of costs, counts, coverage and conditional measurements.
        Conditional quantities are NaN for an empty assignment. The maximum
        error is undefined for fractional purchases.
    """
    require(selective in {"forced", "terminal", "paid"}, "Unknown acceptance rule")
    w = np.atleast_2d(take).astype(float)
    require(w.shape[1] == len(rows) and np.all((w >= 0) & (w <= 1)), "Malformed assignment")

    def pair(column: str) -> np.ndarray:
        """One vector for all initial readings and another for their replacements."""
        return np.asarray([r[column] for r in rows], dtype=float).T

    def mean(values: np.ndarray, count: np.ndarray) -> np.ndarray:
        """Keep empty conditional groups undefined."""
        return np.divide(values, count, out=np.full(values.shape, np.nan), where=count > 0)

    error = pair("error")
    overlap = pair("iou")
    accept = np.ones_like(w)
    complete = np.all((w == 0) | (w == 1), axis=1)
    if selective != "forced":
        require(complete.all(), "Conditional rates need complete assignments")
        passed = pair("issue")
        accept = (1 - w) * (1 if selective == "paid" else passed[0]) + w * passed[1]
    issued = accept.sum(1)
    misses = accept * ((1 - w) * (error[0] > tolerance) + w * (error[1] > tolerance))
    wrong = misses.sum(1)
    residual = accept * ((1 - w) * error[0] + w * error[1])
    iou = accept * ((1 - w) * overlap[0] + w * overlap[1])
    cost = np.array([r["initial_us"] for r in rows]) + w * np.array([r["extra_us"] for r in rows])
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["specimen" if starter else "roi"]].append(i)
    mae, jaccard, rate, dwell = [], [], [], []
    for group in groups.values():
        count = accept[:, group].sum(1)
        mae.append(mean(residual[:, group].sum(1), count))
        jaccard.append(mean(iou[:, group].sum(1), count))
        rate.append(mean(misses[:, group].sum(1), count))
        dwell.append(cost[:, group].mean(1))
    nonempty = np.isfinite(mae).sum(0)
    return {
        "buys": w.sum(1),
        "dwell_sum": cost.sum(1),
        "dwell_mean": cost.mean(1),
        "dwell_balanced": np.mean(dwell, axis=0),
        "issued": issued,
        "coverage": issued / len(rows),
        "wrong": wrong,
        "wrong_all": wrong / len(rows),
        "wrong_issued": mean(wrong, issued),
        "conditional_balanced": mean(np.nansum(rate, axis=0), nonempty),
        "mae": mean(np.nansum(mae, axis=0), nonempty),
        "pooled_mae": mean(residual.sum(1), issued),
        "worst_pp": np.where(complete & (issued > 0), residual.max(1), np.nan),
        "iou": mean(np.nansum(jaccard, axis=0), nonempty),
        "nonempty": nonempty,
    }


def compare(
    rows: list[Row],
    tolerance: float,
    *,
    starter: bool,
    selective: str = "forced",
    joint: bool = False,
    match_kind: bool = False,
) -> tuple[Row, Row, Row]:
    """Return observed, equal-cost random and exact placement diagnostics.

    Args:
        rows: Observation pairs including paid and unpaid alternatives for scoring.
        tolerance: Largest acceptable absolute error in percentage points.
        starter: Use official specimen weighting on the twelve starter fields.
        selective: Refusal convention passed to summaries.
        joint: Enumerate the joint distribution, including ties with the actual rule.
        match_kind: Preserve field type as well as total extra cost and count.

    Returns:
        Scalar metrics for the decision, uniform expectation, and placement counts.
    """
    options = choices(rows, match_kind=match_kind)
    sizes = [len(g) for g in options]
    count = math.prod(sizes)
    actual = np.asarray([r["buy"] for r in rows])
    observed = summaries(rows, actual, tolerance=tolerance, selective=selective, starter=starter)
    ref = {k: float(v[0]) for k, v in observed.items()}
    if not joint:
        pred = uniform_probabilities(len(rows), options)
        trial = summaries(rows, pred, tolerance=tolerance, selective=selective, starter=starter)
    else:
        results = []
        schedules = itertools.product(*options)
        while group := tuple(itertools.islice(schedules, 4096)):
            w = np.zeros((len(group), len(rows)), dtype=bool)
            for i, selection in enumerate(group):
                w[i, list(itertools.chain.from_iterable(selection))] = True
            results.append(
                summaries(rows, w, tolerance=tolerance, selective=selective, starter=starter)
            )
        trial = {k: np.concatenate([r[k] for r in results]) for k in observed}
    require(
        np.allclose(trial["dwell_sum"], ref["dwell_sum"], rtol=0, atol=1e-8)
        and np.allclose(trial["buys"], ref["buys"], rtol=0, atol=1e-8),
        "Unmatched acquisition budget",
    )
    avg = {k: float(v.mean()) if np.isfinite(v).all() else None for k, v in trial.items()}
    checks: Row = {
        "placements": count,
        "movable_panels": sum(n > 1 for n in sizes),
        "at_least_coverage": None,
        "as_good_mae": None,
        "as_low_worst": None,
        "smallest_worst_pp": None,
        "largest_worst_pp": None,
        "as_few_wrong": None,
        "as_good_all": None,
        "zero_wrong": None,
        "matched_coverage": None,
        "min_wrong_at_coverage": None,
        "max_wrong_at_coverage": None,
    }
    if joint:
        enough = trial["issued"] >= ref["issued"]
        same = trial["issued"] == ref["issued"]
        ok = trial["mae"] <= ref["mae"] + 1e-12
        safe = trial["wrong"] <= ref["wrong"]
        worst = trial["worst_pp"]
        if np.isfinite(worst).all():
            checks.update(
                as_low_worst=int((worst <= ref["worst_pp"]).sum()),
                smallest_worst_pp=float(worst.min()),
                largest_worst_pp=float(worst.max()),
            )
        checks.update(
            at_least_coverage=int(enough.sum()),
            as_good_mae=int(ok.sum()),
            as_few_wrong=int(safe.sum()),
            as_good_all=int((ok & safe & enough).sum()),
            zero_wrong=int((trial["wrong"] == 0).sum()),
            matched_coverage=int(same.sum()),
            min_wrong_at_coverage=int(trial["wrong"][same].min()),
            max_wrong_at_coverage=int(trial["wrong"][same].max()),
        )
    return ref, avg, checks
