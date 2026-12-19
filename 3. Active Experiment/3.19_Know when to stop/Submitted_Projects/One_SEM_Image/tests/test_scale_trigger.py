"""Exercise disagreement alerts, feasible placement and selective reporting on invented cases."""

from __future__ import annotations

import itertools
from decimal import Decimal
from typing import Any

import numpy as np
import pytest
import scale_trigger as ctl
from scale_map import Surface
from scale_trigger_inputs import signals


def model(side: int, perc: tuple[int, int, int]) -> Surface:
    """Three exactly nested hard predictions on a power-of-two grid."""
    probabilities = np.zeros((3, side, side), dtype=np.float32)
    for k, target in enumerate(perc):
        probabilities[k].flat[: target * side**2 // 100] = 1
    return Surface.from_outputs(probabilities, side)


def test_midpoint_exact_despite_disagreement() -> None:
    """A cross-grid warning can accompany a correct mid-range measurement."""
    v = signals({256: model(256, (25, 25, 25)), 512: model(512, (75, 75, 75))})
    assert v["D"] == 50
    assert v["S"] == 0
    assert v["Q"] == v["P"] == 0


def test_repeated_fits_disagree() -> None:
    """Changing the seed alone can show a conflict hidden by both ensemble masks."""
    reading = signals({t: model(t, (25, 50, 75)) for t in (256, 512)})
    assert reading["D"] == 0
    assert reading["S"] == 50
    assert reading["P"] == pytest.approx(1 / 6)


def test_same_seed_counts_do_not_bound_ensemble() -> None:
    """Disjoint areas defeat any interpretation as confidence in the ensemble count."""
    maps = {}
    for side in (256, 512):
        v = np.zeros((3, side, side), np.float32)
        for i in range(3):
            v[i, :, i * side // 4 : (i + 1) * side // 4] = 1
        maps[side] = Surface.from_outputs(v, side)
    output = signals(maps)
    assert output["S"] == 0
    assert output["seed256_0"] == 25
    assert output["area256"] == 0
    assert output["Q"] == 50


def test_allow_only_same_count_and_bill() -> None:
    """The most attractive cheap pair cannot replace an expensive and a cheap purchase."""
    rows = [
        {"D": gap, "S": s, "Q": 20, "extra": Decimal(price)}
        for gap, s, price in ((12, 1, "0.3"), (11, 2, "1.7"), (10, 30, "0.3"), (0, 20, "0.3"))
    ]
    assert ctl.choices(rows, "D") == [(0, 1)]
    assert ctl.choices(rows, "S") == [(1, 2)]
    assert ctl.choices(rows, "Q") == [(0, 1), (1, 2), (1, 3)]
    assert ctl.choices(rows, "uniform") == ctl.choices(rows, "Q")
    assert ctl.choices(rows, "S", natural=True) == [(2, 3)]
    assert ctl.choices(rows, "D", natural=True) == [(0, 1)]
    result = ctl.selection(rows, ctl.choices(rows, "Q"))
    assert [r["prob"] for r in result] == [1 / 3, 1, 1 / 3, 1 / 3]
    with pytest.raises(ValueError, match="threshold"):
        ctl.choices(rows, "P", natural=True)


def example(gap: int, first: int, after: int) -> dict[str, Any]:
    """Synthetic flags and reference errors."""
    return {"first_radius": gap, "both_radius": 4, "first_error": first, "both_error": after}


def test_unequal_coverage_is_averaged_per_placement() -> None:
    """The postcheck applies even when the original warning goes unfunded."""
    rows = [example(8, 10, 9), example(4, 4, 3)]
    res = ctl.coverage([(rows, [(0,), (1,)])])
    assert res["ways"] == 2
    assert res["issued"] == 1.5
    assert res["coverage"] == 0.75
    assert res["wrong"] == 0.5
    assert res["wrong_issued"] == 0.25
    assert res["issued_case_mae"] == pytest.approx((6.5 + 3) / 2)
    assert ctl.coverage([([rows[0]], [()])])["wrong_issued"] is None


def test_cartesian_against_brute_force() -> None:
    """Every feasible placement contributes its own conditional error rate."""
    groups: list[tuple[list[ctl.Row], ctl.Options]] = [
        ([example(i + g, i + 6, g + i) for i in range(4)], [(0,), (1,), (3,)]) for g in (2, 4, 6)
    ]
    rates = []
    for opts in itertools.product(*(choices for _, choices in groups)):
        errors = [
            r["both_error" if i in chosen else "first_error"]
            for (cases, _), chosen in zip(groups, opts, strict=True)
            for i, r in enumerate(cases)
            if i in chosen or r["first_radius"] <= 5
        ]
        rates.append(sum(x > 5 for x in errors) / len(errors))
    assert ctl.coverage(groups)["wrong_issued"] == pytest.approx(np.mean(rates))
