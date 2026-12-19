"""Exhaustive truth and schedule comparisons for the area-agreement certificate."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import pytest
from scale_intervals import Option, pooled, profile, window

if TYPE_CHECKING:
    from collections.abc import Sequence


def _brute(groups: Sequence[Sequence[Option]], delta: int) -> list[int]:
    """Independently enumerate every quarter-pixel centre and all schedules on ten pixels."""
    cheapest: dict[int, int] = {}
    for combination in itertools.product(*groups):
        price = sum(r.extra for r in combination)
        for c in range(41):
            hits = sum(abs(4 * r.count - c) * 25 <= 50 + delta for r in combination)
            for q in range(hits + 1):
                cheapest[q] = min(price, cheapest.get(q, price))
    return [cheapest[q] for q in range(len(cheapest))]


@pytest.mark.parametrize("delta", [0, 25, 50])
def test_every_report_and_price(delta: int) -> None:
    """Check all schedules and centres including ties, duplicates and additive prices."""
    for x, y, z in itertools.product((0, 2, 3, 7, 9, 10), repeat=3):
        groups = [
            [Option(x, 0, "a"), Option(y, 3, "b")],
            [Option(y, 0, "a"), Option(5, 2, "b"), Option(z, 4, "c")],
            [Option(z, 1, "a"), Option(10, 4, "b")],
        ]
        result = profile(groups, 10, delta)
        assert list(result.spend) == _brute(groups, delta)
        witness = [
            next(o for o in group if o.label == name)
            for group, name in zip(groups, result.labels, strict=True)
        ]
        assert sum(o.extra for o in witness) == result.spend[-1]
        assert (
            sum(abs(o.count * 1000 - result.centre) <= 10 * (50 + delta) for o in witness)
            == result.passes
        )


@pytest.mark.parametrize("delta", [0, 10, 25, 50])
def test_fixed_reports_match_direct_combinations(delta: int) -> None:
    """Every feasible subset has a span no larger than twice the allowed radius."""
    points = (0, 5, 10, 12, 16, 83, 98, 100)
    for samples in itertools.combinations_with_replacement(points, 4):
        bound = window(samples, 100, delta)
        expected = max(
            len(combo)
            for k in range(1, len(samples) + 1)
            for combo in itertools.combinations(samples, k)
            if 10 * (max(combo) - min(combo)) <= 100 + 2 * delta
        )
        assert bound[0] == expected
        assert profile([[Option(v, 0, "fast")] for v in samples], 100, delta).passes == expected
        assert bound[-1] == max(0, (max(samples) - min(samples) - 10) / 2)


def test_same_error_can_hide_any_shared_bias() -> None:
    """An optimistic zero-miss certificate is compatible with every actual report failing."""
    options = [[Option(60, 0, "same")]] * 4
    assert profile(options, 100, 0).passes == 4
    assert profile(options, 100, 0, fixed=28).passes == 0


def test_inclusive_endpoint_and_fractional_centre() -> None:
    """Two one-pixel counts separated by ten points agree only at a midpoint of half a pixel."""
    data = [[Option(2, 0, "x")], [Option(3, 0, "x")]]
    result = profile(data, 10, 0)
    assert result.passes == 2
    assert result.centre == 2500
    assert max(profile(data, 10, 0, fixed=v).passes for v in range(11)) == 1


def test_spending_is_condition_specific() -> None:
    """Two low-error options for one condition cannot pay for two passes."""
    groups = [[Option(17, 0, "a"), Option(16, 3, "b")], [Option(48, 0, "a"), Option(15, 9, "b")]]
    assert profile(groups, 100, 0).spend == (0, 0, 9)
    assert profile(groups, 100, 0, fixed=48).spend == (0, 0)
    assert profile([[Option(2, 5, "x")], [Option(9, 7, "y")]], 10, 0).spend == (12, 12)


def test_pricing_at_each_pass_count() -> None:
    """Compare the min-plus calculation with joint enumeration over three independent fields."""
    inputs = ([0, 0, 4, 10], [3, 3, 3, 5, 17], [0, 9])
    expected = []
    for q in range(1 + sum(len(c) - 1 for c in inputs)):
        costs = [
            sum(c[i] for i, c in zip(picks, inputs, strict=True))
            for picks in itertools.product(*(range(len(c)) for c in inputs))
            if sum(picks) >= q
        ]
        expected.append(min(costs))
    assert pooled(inputs) == expected


def test_changes_in_the_achieving_centre() -> None:
    """The best fixed-price and best attainable counts can require different truths."""
    offers = [
        [Option(20, 0, "a"), Option(75, 9, "b")],
        [Option(24, 0, "a"), Option(73, 5, "b")],
        [Option(80, 0, "a")],
    ]
    full = profile(offers, 100, 0)
    assert full.spend == (0, 0, 0, 14)
    assert profile(offers, 100, 0, fixed=75).spend == (0, 0, 5, 14)


def test_reject_malformed_inputs() -> None:
    """Do not silently skip an unavailable method or use negative prices."""
    for opt in ([], [Option(2, -1, "a")], [Option(111, 0, "b")], [Option(2, 0, "x")] * 2):
        with pytest.raises(ValueError, match=r"Empty|Inconsistent"):
            profile([opt], 100, 0)
    with pytest.raises(ValueError, match="Empty"):
        profile([], 100, 0)
    with pytest.raises(ValueError, match="Bad single"):
        window([20], 100, -1)
    with pytest.raises(ValueError, match="Invalid marginal"):
        pooled([[0, 2, 1]])
