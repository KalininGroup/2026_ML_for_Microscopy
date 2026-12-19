"""Verify the endpoint rule and the cost-conditioned control with no SEM measurements."""

from __future__ import annotations

import itertools
from decimal import Decimal
from statistics import fmean
from typing import Any

import pytest
import scale_guard as g
import scale_guard_score as sc

N = g.CELLS
Row = dict[str, Any]


def test_intersection() -> None:
    """The warning is exactly equivalent to the declared closed-interval definition."""
    for a, b in itertools.product(range(101), repeat=2):
        overlap = set(range(max(0, a - 5, b - 5), min(100, a + 5, b + 5) + 1))
        expected = "interior"
        if not overlap:
            expected = "conflict"
        elif 0 in overlap:
            expected = "empty"
        elif 100 in overlap:
            expected = "full"
        assert g.classify((a, b), total=100) == expected


@pytest.mark.parametrize(("a", "b"), [(12, 22), (25, 33), (5, 6), (90, 94)])
def test_no_exposure(a: int, b: int) -> None:
    """No requested exposure means the callback is never touched."""

    def fail() -> g.Pair:
        """Reject a gratuitous call for an extra exposure."""
        pytest.fail("Looked at an unbought exposure")

    order = g.decide((a * N // 100, b * N // 100), fail, "extended")
    assert not order["purchased"]
    assert order["issued"]


def test_recheck_matters() -> None:
    """After an initial conflict a blank second observation needs the endpoint postcheck."""
    first = (N // 3, 0)
    assert g.decide(first, lambda: (0, 0), "conflict")["issued"] == 1
    assert g.decide(first, lambda: (0, 0), "extended")["issued"] == 0


def test_disjoint_purchases() -> None:
    """The additional guard can only spend when the old rule would have stopped."""
    for a, b in itertools.product((0, N // 20, N // 10, N // 2, N - 1, N), repeat=2):
        old = g.decide((a, b), lambda: (0, N), "conflict")
        new = g.decide((a, b), lambda: (0, N), "extended")
        assert new["purchased"] - old["purchased"] == int(new["reason"] in ("empty", "full"))


def _case(i: int, charge: Decimal) -> Row:
    """Construct a pair of detector readings for a known case."""
    return {
        "case": str(i),
        "roi": str(i),
        "sem": "Device",
        "voltage": 5000,
        "specimen": "One",
        "extra": charge,
        "paid_us": str(charge * 2),
        "first_error": 2 * i + 1,
        "reason": "conflict" if i == 0 else "empty" if i in (1, 3) else "interior",
        "purchased": int(i in (0, 1, 3)),
    }


def test_conditional_uniform_matches_enumeration() -> None:
    """The fixed request cannot move, and only the other two fees may be reassigned."""
    rows = [_case(i, Decimal(str(f))) for i, f in enumerate((0.5, 0.1, 0.2, 0.3, 0.2))]
    always = {r["case"]: {**r, "error": 7 - i, "miss": int(7 - i > 5)} for i, r in enumerate(rows)}
    actual = sc.uniform(rows, always)
    groups = ({0, 1, 3}, {0, 2, 4})
    assert actual["ways"] == len(groups)
    assert actual["added"] == 2
    assert actual["fixed_panels"] == 0
    cases = [[7 - i if i in picked else 2 * i + 1 for i in range(len(rows))] for picked in groups]
    assert actual["uniform_error"] == pytest.approx(fmean(fmean(v) for v in cases))
    assert actual["uniform_misses"] == fmean(sum(y > 5 for y in v) for v in cases)
    assert actual["uniform_dwell"] == pytest.approx((1.3 + 0.9) / 5)


def test_selective_denominators_when_every_report_is_withheld() -> None:
    """Count all charges even in a panel with no issued estimates."""
    row = {
        **_case(0, Decimal("0.3")),
        "first_miss": 1,
        "silent": 0,
        "error": 7,
        "miss": 1,
        "wrong": 0,
        "issued": 0,
        "fixed": 0,
        "induced": 0,
    }
    out = sc.metrics([row])
    assert out["wrong_issued"] is None
    assert out["wrong_all"] == 0
    assert out["issued_mae"] is None
    assert out["dwell"] == 0.6


def test_paid_sequence_and_restriction() -> None:
    """Both readouts pay both fees even if the second alone supplies the estimate."""
    e = {
        "identifier": "case",
        "specimen": "AsCast",
        "views": {
            "bse_low": {"dwell_s": 0.3e-6, "file_id": 30},
            "se_low": {"dwell_s": 0.3e-6, "file_id": 33},
        },
    }
    events = []

    def observe(option: str) -> g.Pair:
        """Return a controlled pair of counts and record the request."""
        events.append(option)
        return (0, 0) if option == "bse" else (N // 4, N // 4)

    row = g.play(e, "compact", "se", "extended", observe)
    assert events == ["bse", "se"]
    assert row["ids"] == "30;33"
    assert Decimal(row["paid_us"]) == Decimal("0.6")
    assert row["issued"] == 1
    with pytest.raises(ValueError, match="Unobserved"):
        g.play(e, "swap5", "se", "extended", observe)


def test_invalid_range() -> None:
    """Out-of-support estimates cannot silently trigger a paid action."""
    with pytest.raises(ValueError, match="Invalid"):
        g.classify((0, N + 1))
