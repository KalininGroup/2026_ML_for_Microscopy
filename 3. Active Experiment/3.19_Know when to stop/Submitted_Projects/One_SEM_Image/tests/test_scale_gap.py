"""Check tolerance widths against direct decisions without using measured outcomes."""

from __future__ import annotations

from itertools import product

import pytest
from scale_gap import account, act, average, intervals, summary


def _case(q: int, a: int, b: int, u: int, v: int, key: str = "one") -> dict:
    """Create one observation for the tolerance sweep."""
    return {
        "roi": key,
        "both_us": 1,
        "first_us": 0.5,
        "all_distance": max(min(a, b, u, v) - q, q - max(a, b, u, v), 0),
        **{"first_" + k: x for k, x in intervals(q, a, b).items()},
        **{"both_" + k: x for k, x in intervals(q, u, v).items()},
    }


def test_widths_equal_integrals() -> None:
    """All error/radius breakpoints here are on half integers, so midpoint bins are exact."""
    for q, a, b in product(range(9), repeat=3):
        case = _case(q, a, b, 1, 6)
        decisions = [act(case, t / 2 + 0.25) for t in range(16)]
        assert sum(r["silent_misses"] for r in decisions) == 2 * case["first_silent"]
        assert (
            sum(r["triggers"] and not r["initial"] for r in decisions)
            == 2 * case["first_warn_pass"]
        )
        assert sum(r["targeted"] for r in decisions) == 2 * case["first_warn_miss"]
        assert min(abs(q - x) for x in range(min(a, b), max(a, b) + 1)) == case["first_silent"]


@pytest.mark.parametrize(
    ("q", "a", "b", "buy", "miss", "outside"),
    [
        (30, 25, 35, False, False, False),
        (20, 25, 35, False, True, False),
        (19, 25, 35, False, True, True),
        (26, 20, 32, True, False, False),
        (0, 0, 20, True, True, False),
        (25, 0, 0, False, True, True),
    ],
)
def test_midpoint_counterexamples(
    q: int, a: int, b: int, *, buy: bool, miss: bool, outside: bool
) -> None:
    """Differentiate the midpoint miss, trigger and impossibility at five."""
    report = act(_case(q, a, b, q, q), 5)
    assert (report["triggers"], report["initial"], report["silent_unmixable"]) == (
        buy,
        miss,
        outside,
    )
    assert report["rescued"] == (buy and miss)
    assert report["dwell"] == (0.5 if not buy else 1)


def test_second_detector_can_induce_or_hide_an_error() -> None:
    """The invoice is unchanged by the final acceptance decision."""
    report = act(_case(50, 40, 60, 10, 26), 5)
    assert report["induced"]
    assert not report["issued"]
    assert not report["wrong"]
    assert report["final"]
    assert report["dwell"] == 1


def test_equal_tracings() -> None:
    """Repeated conditions carry equal total weight per tracing for widths and costs."""
    rows = [_case(50, 50, 50, 50, 50)] * 4 + [_case(50, 0, 20, 20, 30, "two")]
    assert average(rows, "first_silent") == 15
    a = account(rows, "toy")[0]
    assert a["error"] == 20
    assert a["all_four_lower_pp"] == 10
    s = summary(rows, "toy", 5)
    assert s["dwell_us"] == 0.75
    assert s["forced_mae_pp"] == 12.5
    assert s["initial"] == 1
    assert s["targeted"] == 1
    assert s["wrong"] == 1


def test_invalid_area_and_tolerance_rejected() -> None:
    """Reject non-finite readings or thresholds outside the percentage range."""
    with pytest.raises(ValueError, match="Invalid percentage"):
        intervals(2, float("nan"), 40)
    with pytest.raises(ValueError, match="Invalid tolerance"):
        act(_case(30, 40, 50, 20, 20), -1)
