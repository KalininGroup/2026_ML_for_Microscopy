"""Exact acquisition and compatibility bounds for repeated area measurements of one field."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

from common import require

if TYPE_CHECKING:
    from collections.abc import Sequence

# Coordinates are in thousandths of a pixel. An area fraction of 5% spans 50 * pixels.
UNIT = 1000


@dataclass(frozen=True)
class Option:
    """One attainable foreground count and its incremental cost in exact common units."""

    count: int
    extra: int
    label: str


@dataclass(frozen=True)
class Bound:
    """Minimum spending for at least 0,1,...,m passes, with a witness at the maximum."""

    spend: tuple[int, ...]
    centre: int
    labels: tuple[str, ...]
    passing: tuple[bool, ...]

    @property
    def passes(self) -> int:
        """Return the largest compatible set size."""
        return len(self.spend) - 1


def profile(
    cases: Sequence[Sequence[Option]],
    pixels: int,
    delta: int,
    *,
    fixed: int | None = None,
) -> Bound:
    """Minimise additional dwell at every possible number of successful measurements.

    Args:
        cases: Each condition has one or more eligible, complete reporting schedules.
        pixels: Number of pixels on the common support.
        delta: Allowed area departure from the common centre in tenths of a percentage point.
        fixed: Constrain the common centre to this particular reference pixel count.

    Returns:
        Exact lower envelope in passes and integer price units. The final centre is expressed
        in thousandths of a pixel. Earlier points on the envelope may require other centres.

    Raises:
        ValueError: If an input count, cost, tolerance or choice set is invalid.
    """
    require(bool(cases) and all(cases) and pixels > 0 and delta >= 0, "Empty or invalid study")
    require(fixed is None or 0 <= fixed <= pixels, "Invalid reference")
    for options in cases:
        require(
            all(0 <= o.count <= pixels and o.extra >= 0 and o.label for o in options)
            and len({o.label for o in options}) == len(options),
            "Inconsistent reporting options",
        )
    radius = pixels * (50 + delta)
    # A nonempty intersection of closed intervals contains its leftmost feasible point.
    centres = (
        {max(0, choice.count * UNIT - radius) for row in cases for choice in row}
        if fixed is None
        else {fixed * UNIT}
    )
    baseline = [min(row, key=_price) for row in cases]
    start = sum(o.extra for o in baseline)
    curve = [start]
    witness: tuple[int, tuple[str, ...], tuple[bool, ...]] | None = None
    for centre in sorted(centres):
        choices = []
        possible = []
        premiums = []
        for row, cheap in zip(cases, baseline, strict=True):
            inside = [o for o in row if abs(o.count * UNIT - centre) <= radius]
            picked = min(inside, key=_price) if inside else cheap
            choices.append(picked.label)
            possible.append(bool(inside))
            if inside:
                premiums.append(picked.extra - cheap.extra)
        running = list(itertools.accumulate(sorted(premiums), initial=start))
        if (
            witness is None
            or len(running) > len(curve)
            or (len(running) == len(curve) and running[-1] < curve[-1])
        ):
            witness = (centre, tuple(choices), tuple(possible))
        for q, value in enumerate(running):
            if q == len(curve):
                curve.append(value)
            else:
                curve[q] = min(curve[q], value)
    if witness is None:
        raise ValueError("No compatible centre tested")
    result = Bound(tuple(curve), *witness)
    require(sum(result.passing) == result.passes and sorted(curve) == curve, "Invalid envelope")
    return result


def _price(choice: Option) -> tuple[int, str]:
    """Break ties by label without changing a price or success count."""
    return choice.extra, choice.label


def pooled(curves: Sequence[Sequence[int]]) -> list[int]:
    """Combine independent fields for a given total number of required passes by min-plus DP."""
    require(bool(curves) and all(curves), "At least one priced schedule per field")
    previous = [0]
    for curve in curves:
        require(curve[0] >= 0 and list(curve) == sorted(curve), "Invalid marginal bound")
        unavailable = 1 + previous[-1] + curve[-1]
        next_row = [unavailable] * (len(previous) + len(curve) - 1)
        for i, total in enumerate(previous):
            for j, extra in enumerate(curve):
                next_row[i + j] = min(next_row[i + j], total + extra)
        require(next_row == sorted(next_row) and next_row[-1] < unavailable, "Infeasible budget")
        previous = next_row
    return previous


def window(
    counts: Sequence[int], pixels: int, delta: int
) -> tuple[int, int, int, int | None, float]:
    """Return one densest interval and a shortest excluded larger group as a certificate."""
    require(
        bool(counts) and pixels > 0 and delta >= 0 and all(0 <= x <= pixels for x in counts),
        "Bad single-method estimates",
    )
    x = sorted(counts)
    width = 2 * (50 + delta) * pixels
    best = 0
    left = 0
    lo = hi = x[0]
    for right, last in enumerate(x):
        while UNIT * (last - x[left]) > width:
            left += 1
        if right - left + 1 > best:
            best = right - left + 1
            lo, hi = x[left], last
    next_span = min((x[j + best] - v for j, v in enumerate(x[:-best])), default=None)
    require(next_span is None or next_span * UNIT > width, "Larger set also lies within tolerance")
    critical = max(0, 50 * (x[-1] - x[0]) - 5 * pixels) / pixels
    return best, lo, hi, next_span, critical
