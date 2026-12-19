"""Check per-field decisions and the scorecard's treatment of unreported fields."""

from __future__ import annotations

import pytest
from common import SAMPLES
from scale_scorecard import standard, starter_trace


def test_starter_trace_separates_first_action_from_final_measurement() -> None:
    """Keep the original trigger but use the paid reader's uncertainty and cumulative cost."""
    first = {
        "fine_pct": 24.0,
        "coarse_pct": 36.0,
        "gap_pp": 12.0,
        "action": "request SE",
        "reason": "grid disagreement",
        "cumulative_us_per_pixel": 0.3,
        "donor_errors": {"max_error_pp": 8.0},
    }
    paid = {
        "reader": "both",
        "cumulative_us_per_pixel": 0.6,
        "donor_errors": {"max_error_pp": 5.0, "range_pct": [20.0, 30.0]},
    }
    record = {
        "rule": "trained",
        "starter": True,
        "field": "detail",
        "ids": "8;12",
        "steps": [first, paid],
        "fraction": 0.25,
        "reference": 0.28,
        "forced_error": 3.0,
        "iou": 0.8,
        "wrong": False,
    }
    (row,) = starter_trace([record, {**record, "starter": False}, {**record, "rule": "sentinel"}])
    assert row["first_action"] == "request SE"
    assert row["estimate_from"] == "BSE + SE"
    assert row["dwell_us_per_pixel"] == 0.6
    assert row["reported_pct"] == 25
    assert row["first_error_pp"] == pytest.approx(4.0)
    assert row["final_error_pp"] == 3.0
    assert row["if_cutoff"] == "issue"
    assert (row["lower_pct"], row["upper_pct"]) == (20, 30)


def test_conditional_and_pooled_rates() -> None:
    """One correct report in an emptying fold changes the two rates differently."""
    sample = [
        {
            "roi": f"{s}_{i}",
            "specimen": s,
            "accepted": str(j == 0 or (j == 1 and i == 0)),
            "error_pp": "7" if j == 0 and i == 0 else "5",
            "iou": "",
            "cost_proxy": str(1024**2 * 0.4),
        }
        for j, s in enumerate(SAMPLES)
        for i in range(4)
    ]
    clean = {r["specimen"]: r for r in standard("test", sample)}
    assert clean[SAMPLES[2]]["wrong_issued"] is None
    assert clean[SAMPLES[2]]["mae_pp"] is None
    assert clean[SAMPLES[2]]["sum_us"] == pytest.approx(1.6)
    overall = clean["all"]
    assert overall["issued"] == 5
    assert overall["wrong"] == 1
    assert overall["wrong_all"] == 1 / 12
    assert overall["wrong_issued"] == 1 / 5
    assert overall["macro_wrong_issued"] == 1 / 8
    assert overall["iou"] is None
    assert overall["mae_pp"] == 5.25
    with pytest.raises(ValueError, match="starter"):
        standard("test", sample[:-1])
