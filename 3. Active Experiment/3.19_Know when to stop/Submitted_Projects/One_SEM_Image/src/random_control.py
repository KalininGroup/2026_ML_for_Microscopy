"""Exact conditional placement control for three equal-crop SEM specimen folds."""

from __future__ import annotations

from itertools import permutations, product
from math import fsum, isclose, isfinite, prod, ulp
from operator import gt, lt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_EXTRAS = {"se_low", "bse_high", "se_high"}
Assignment = tuple[tuple[str, ...], ...]


def random_schedules(
    costs: Sequence[Mapping[str, float]], schedules: Assignment
) -> list[Assignment]:
    """Reassign four complete extra-view sequences at identical incremental dwell.

    Args:
        costs: View dwell in microseconds per pixel for each destination ROI.
            Low BSE is already paid for and does not enter the comparison.
        schedules: Four ordered tuples of distinct purchases after low BSE,
            including an empty tuple for every ROI without an upgrade.

    Returns:
        Each feasible assignment once, with the original first. Uniform choice
        among these entries preserves both the sequence multiset and view counts.

    Raises:
        ValueError: If fold size, view names, uniqueness or dwell grid is invalid.
    """
    if len(costs) != 4 or len(schedules) != 4:
        raise ValueError("Supply costs and schedules for exactly four ROIs.")
    for sequence in schedules:
        if not set(sequence) <= _EXTRAS or len(sequence) != len(set(sequence)):
            raise ValueError("Each sequence must contain only distinct extra views.")
    if any(not _EXTRAS.issubset(row) for row in costs):
        raise ValueError("Missing extra-view dwell at a destination ROI.")
    ticks = [{view: _ticks(row[view]) for view in _EXTRAS} for row in costs]

    def dwell(assignment: Assignment) -> int:
        """Charge every purchase at the receiving ROI in 0.1 microsecond units."""
        return sum(ticks[i][view] for i, sequence in enumerate(assignment) for view in sequence)

    target = dwell(schedules)
    return [a for a in dict.fromkeys(permutations(schedules)) if dwell(a) == target]


def random_summary(
    fold_outcomes: Sequence[Sequence[float | None]],
    adaptive: float | None,
    *,
    higher_is_better: bool = False,
) -> dict[str, float | int | None]:
    """Summarize every equally weighted combination of three specimen scores.

    Args:
        fold_outcomes: One list per specimen, one score per distinct assignment.
            Keep ties and pass None for an undefined score.
        adaptive: Observed three-specimen mean, or None if undefined.
        higher_is_better: Use the upper tail for metrics such as IoU.

    Returns:
        Assignment counts, mean, extrema, inverse empirical CDF percentiles and
        inclusive tail probability. Any undefined combination makes unconditional
        summaries null. A missing adaptive score alone suppresses only comparisons.

    Raises:
        ValueError: If a fold is missing or empty, or a score is nonfinite.
    """
    if len(fold_outcomes) != 3 or any(len(fold) == 0 for fold in fold_outcomes):
        raise ValueError("Supply exactly three nonempty lists of fold outcomes.")
    valid = [[float(x) for x in fold if x is not None] for fold in fold_outcomes]
    if any(not isfinite(x) for fold in valid for x in fold) or (
        adaptive is not None and not isfinite(adaptive)
    ):
        raise ValueError("Scores must be finite or None.")

    total = prod(map(len, fold_outcomes))
    count = prod(map(len, valid))
    summary: dict[str, float | int | None] = {
        "n_assignments": total,
        "n_valid": count,
        "n_null": total - count,
        "mean": None,
        "min": None,
        "max": None,
        "p05": None,
        "p95": None,
        "n_tied": None,
        "n_at_least_as_good": None,
        "p_random_at_least_as_good": None,
    }
    if count != total:
        return summary

    means = sorted(fsum(triple) / 3 for triple in product(*valid))
    summary.update(
        mean=fsum(means) / count,
        min=means[0],
        max=means[-1],
        p05=means[(count - 1) // 20],
        p95=means[(19 * count - 1) // 20],
    )
    if adaptive is not None:
        better = gt if higher_is_better else lt
        ties = wins = 0
        for value in means:
            # The starter may have summed the same three scores in a different order.
            if isclose(value, adaptive, rel_tol=1e-15):
                ties += 1
            elif better(value, adaptive):
                wins += 1
        summary.update(
            n_tied=ties,
            n_at_least_as_good=wins + ties,
            p_random_at_least_as_good=(wins + ties) / count,
        )
    return summary


def _ticks(dwell_us: float) -> int:
    """Convert to positive integer tenths allowing only floating-point roundoff."""
    scaled = 10 * dwell_us
    if not isfinite(scaled) or scaled < 0.5 or abs(scaled - round(scaled)) > 4 * ulp(scaled):
        raise ValueError("Expected finite positive dwell in multiples of 0.1 microseconds.")
    return round(scaled)
