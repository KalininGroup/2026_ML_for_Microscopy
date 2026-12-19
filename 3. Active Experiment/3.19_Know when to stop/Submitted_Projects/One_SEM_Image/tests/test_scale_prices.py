"""Check random acquisition placement independently on tiny asymmetric panels."""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
import pytest
from scale_prices import choices, compare, summaries

Row = dict[str, Any]


def panel() -> list[Row]:
    """Two interchangeable cheap views and a more expensive view in two specimens."""
    return [
        {
            "roi": f"{s}_{kind}_region",
            "specimen": s,
            "sem": "M",
            "voltage": 5,
            "initial_us": 0.3,
            "extra_us": 0.3 if i < 2 else 0.5,
            "buy": i == 0,
            "error": [(8.0, 0.0), (5.0, 6.0), (1.0, 0.0)][i],
            "iou": [0.9, 0.7],
            "issue": [(False, True), (True, False), (True, True)][i],
        }
        for s in ("A", "B")
        for i, kind in enumerate(("Detail", "Overview", "Other"))
    ]


def test_cost_and_field_type() -> None:
    """An equally sized purchase at a different price is not a valid permutation."""
    rows = panel()
    assert choices(rows) == [[(0,), (1,)], [(3,), (4,)]]
    assert choices(rows, match_kind=True) == [[(0,)], [(3,)]]
    obs, avg, detail = compare(rows, 5, starter=True, joint=True)
    assert detail["placements"] == 4
    assert detail["movable_panels"] == 2
    assert detail["as_good_mae"] == 1
    assert obs["wrong"] == 0
    assert avg["wrong"] == 2
    assert avg["dwell_sum"] == pytest.approx(2.4)
    _, direct, _ = compare(rows, 5, starter=True)
    # The worst of the expected errors would miss the worst realised fields.
    assert avg["worst_pp"] == (5 + 8 + 8 + 8) / 4
    assert detail["as_low_worst"] == 1
    assert detail["smallest_worst_pp"] == 5
    assert detail["largest_worst_pp"] == 8
    assert direct["worst_pp"] is None
    assert {k: v for k, v in avg.items() if k != "worst_pp"} == pytest.approx(
        {k: v for k, v in direct.items() if k != "worst_pp"}
    )


def test_refusal_after_payment() -> None:
    """Holding receipts fixed and rechecking only purchased views are different controls."""
    rows = panel()
    a, b, d = compare(rows, 5, starter=True, selective="terminal", joint=True)
    assert a["issued"] == 6
    assert b["issued"] == 4
    assert d["matched_coverage"] == 1
    assert b["wrong"] == 0
    assert a["worst_pp"] == 5
    assert b["worst_pp"] == (5 + 5 + 5 + 1) / 4
    assert b["dwell_sum"] == pytest.approx(a["dwell_sum"])
    _, c, _ = compare(rows, 5, starter=True, selective="paid", joint=True)
    assert c["issued"] == 5
    assert c["wrong"] == 1
    # Conditional rates must be averaged over allocations, not computed from mean counts.
    assert c["wrong_issued"] == pytest.approx((0 + 1 / 5 + 1 / 5 + 2 / 4) / 4)
    with pytest.raises(ValueError, match="complete assignments"):
        compare(rows, 5, starter=True, selective="paid")


def test_repeated_fields_and_no_issues() -> None:
    """Balance fields first and preserve nulls when the final report is refused."""
    a, b, _ = panel()[:3]
    rows = [a, b, {**a, "error": (20, 0)}]
    out = summaries(rows, np.zeros(3), tolerance=5, starter=False)
    assert out["mae"][0] == ((8 + 20) / 2 + 5) / 2
    assert out["pooled_mae"][0] == (8 + 5 + 20) / 3
    out = summaries(rows, np.array([0, 1, 0]), tolerance=5, selective="terminal")
    assert out["issued"][0] == 0
    assert out["wrong_all"][0] == 0
    assert np.isnan(out["wrong_issued"][0])
    assert np.isnan(out["mae"][0])
    assert np.isnan(out["worst_pp"][0])
    _, conditional, checks = compare([a, b], 5, starter=False, selective="terminal", joint=True)
    assert conditional["worst_pp"] is None
    assert checks["as_low_worst"] is None


def test_exhaustive_priced_schedules() -> None:
    """Check all allowed control placements against a separate scalar calculation."""
    rows = panel()
    for a, b in product((False, True), repeat=2):
        rows[0]["buy"] = a
        rows[1]["buy"] = b
        choices_a = [(a, b)] if a == b else [(a, b), (b, a)]
        errors = []
        for x, y in product(choices_a, ((1, 0), (0, 1))):
            selected = (*x, 0, *y, 0)
            errors.append(sum(r["error"][j] for r, j in zip(rows, selected, strict=True)) / 6)
        _, random, _ = compare(rows, 5, starter=True, joint=True)
        assert random["mae"] == pytest.approx(np.mean(errors))
