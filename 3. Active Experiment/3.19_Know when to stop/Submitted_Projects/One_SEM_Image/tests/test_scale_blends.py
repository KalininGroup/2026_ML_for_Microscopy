"""Small-grid counterexamples and exact accounting for the area-mixture audit."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
import scale_blends as blends


def _card(base: int, rank: int, se: int, long: int) -> list[dict[str, Any]]:
    """Make comparison rows with controlled exposure counts."""
    return [
        {"name": name, "count": n, "extra_ticks": k * blends.TICKS}
        for name, n, k in (
            ("low_256", base, 0),
            ("locate_256", rank, 0),
            ("both_256", se, 1),
            ("long_256", long, 10),
        )
    ]


def test_cheapest_pass_may_miss_the_lowest_error() -> None:
    """One view reaches the near tolerance edge, the costlier view reaches the truth."""
    row, _ = blends.evaluate(_card(1, 2, 8, 14), 9, pixels=20)
    assert row.get("cheapest_pass") == "add_se"
    assert row["cheapest_min_error"] == "add_long"
    assert row["extra_us_to_pass"] == 1.0
    assert row["extra_us_to_min_error"] == 10.0
    assert row["add_se_signed_pp"] == -5.0
    assert row["both_additions_signed_pp"] == 0.0
    assert row["both_additions_extra_us"] == 11.0


def test_shared_exposure_and_interpolation() -> None:
    """Two low-BSE readings can bracket an area without any new acquisition."""
    row, _ = blends.evaluate(_card(0, 20, 2, 18), 7, pixels=20)
    assert row.get("cheapest_pass") == "initial"
    assert row["initial_wrong_single"]
    assert row["extra_us_to_pass"] == 0.0
    assert not row["initial_wrong"]


def test_all_under_count() -> None:
    """A same-sided bias can survive every combination."""
    row, _ = blends.evaluate(_card(2, 1, 7, 5), 9, pixels=20)
    assert row.get("cheapest_pass") == "impossible"
    assert row["extra_us_to_pass"] is None
    assert row["both_additions_signed_pp"] == -10.0


def test_one_addition_suffices_for_any_target() -> None:
    """Enumerate all four-report tables on a small grid, including duplicate endpoints."""
    for a, b, c, d in itertools.product(range(6), repeat=4):
        row, spans = blends.evaluate(_card(a, b, c, d), 2, pixels=5)
        available = set(range(min(a, b, c), 1 + max(a, b, c))) | set(
            range(min(a, b, d), 1 + max(a, b, d))
        )
        assert available == set(range(min(a, b, c, d), 1 + max(a, b, c, d)))
        for t in range(6):
            assert abs(spans["both_additions"].residual(t)) == min(abs(i - t) for i in available)
        assert row["cheapest_min_error"] != "both_additions"


@pytest.mark.parametrize("delta", [0, 5])
def test_maximum_joint_agreement(delta: int) -> None:
    """Direct grid search including the endpoints of the expanded intervals."""
    intervals = [
        blends.Span(lo, hi, 0) for lo, hi in itertools.combinations_with_replacement(range(6), 2)
    ]
    for trio in itertools.combinations_with_replacement(intervals, 3):
        best = min(
            sum(centre < 20 * x.lo - 5 - delta or centre > 20 * x.hi + 5 + delta for x in trio)
            for centre in range(101)
        )
        assert blends.incompatible(trio, 5, delta) == best


def test_invalid_options_and_costs() -> None:
    """Reject duplicate price claims, missing exposures and invalid ranges."""
    rows = _card(1, 2, 3, 4)
    rows[1]["extra_ticks"] = 1
    with pytest.raises(ValueError, match="Inconsistent"):
        blends.evaluate(rows, 2, pixels=4)
    with pytest.raises(ValueError, match="Incomplete invoice"):
        blends.evaluate(_card(1, 2, 3, 4)[:-1], 2, pixels=4)
    with pytest.raises(ValueError, match="Empty or invalid"):
        blends.incompatible([blends.Span(8, 3, 2)], 4)
