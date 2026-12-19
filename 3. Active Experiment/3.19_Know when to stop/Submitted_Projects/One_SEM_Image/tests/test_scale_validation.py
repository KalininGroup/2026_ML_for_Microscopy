"""Check the score-independent choices and the two denominators of wrong stops."""

from __future__ import annotations

from typing import Any

import pytest
from scale_validation import (
    alarm,
    intervals,
    outcomes,
    precheck,
    scaled_error,
    select,
    uncertainty,
)

Row = dict[str, Any]


def test_early_prices_do_not_need_the_target_or_either_second_image() -> None:
    """A different calibration source can reverse a decision at the same dwell."""
    action: Row = {
        "fold": "01",
        "sem": "scope",
        "voltage": 1,
        "case": "sample",
        "specimen": "C",
        "cohort": "additional",
        "first_id": 20,
        "paid_id": 21,
        "reader": "both",
        "buy": True,
        "reason": "grid disagreement",
        "tolerance": 5.0,
        "initial_us": 0.3,
        "extra_us": 0.5,
    }
    models = {
        "01": {
            "starter": {"errors": {"both": {"max_pp": 5.1}}},
            "settings": {"scope/1": {"errors": {"both": {"max_pp": 5.0}}}},
        }
    }
    fixed, matched = precheck(
        [{**action, "policy": k} for k in ("trained", "setting", "alert")], models
    )
    assert fixed["original_us"] == matched["original_us"] == 0.8
    assert fixed["early_id"] is None
    assert not fixed["issued"]
    assert fixed["early_us"] == 0.3
    assert matched["early_id"] == 21
    assert matched["issued"]
    assert matched["early_us"] == 0.8


def test_alert_boundaries() -> None:
    """Endpoints trigger a purchase at equality. A disagreement has to exceed the limit."""
    assert alarm(20, 10, "alert", 5) == "no alarm"
    assert alarm(21, 10, "alert", 5) == "disagreement"
    assert alarm(5, 5, "alert", 5) == "extreme"
    assert alarm(95, 95, "alert", 5) == "extreme"
    assert alarm(5, 2, "gap", 5) == "no alarm"
    assert alarm(45, 80, "endpoint", 5) == "no alarm"
    assert select("frozen", 14, 8, {}, "", 2)[2] is False
    assert select("alert", 14, 8, {}, "", 2)[2] is True
    with pytest.raises(ValueError, match="Unknown"):
        select("other", 20, 20, {}, "", 5)


def test_different_uses_of_a_paid_frame() -> None:
    """A rule fitted only to grid differences can leave a low-contrast failure uncorrected."""
    model = {
        "range": {"lower_pct": 24, "upper_pct": 78, "paid": "both", "gap_pp": 12},
        "gap": {"lower_pct": 0, "upper_pct": 100, "paid": "se", "gap_pp": 6},
    }
    assert select("trained", 15, 14, model, "low", 5) == ("outside training range", "both", True)
    assert select("trained-gap", 15, 14, model, "low", 5) == ("no alarm", "se", False)
    assert select("setting-gap", 32, 24, model, "low", 5) == ("grid disagreement", "se", True)
    assert select("voltage", 32, 24, model, "low", 5)[2] is False
    assert select("voltage", 32, 24, model, "both", 5)[1:] == ("both", True)


def sample() -> tuple[Row, Row, Row]:
    """The paid detector improves area error but ends right on the tolerance boundary."""
    action = {
        "case": "one",
        "specimen": "C",
        "sem": "M",
        "voltage": 5000,
        "fold": "01",
        "policy": "alert",
        "cohort": "additional",
        "tolerance": 5,
        "initial_us": 0.3,
        "extra_us": 0.5,
        "fine_pct": 42,
        "coarse_pct": 57,
        "reader": "se",
        "second": "se",
        "buy": True,
    }
    measured = {
        "one": {"truth": 25, "low": 42, "se": 30, "coarse_se": 45, "low_iou": 0.25, "se_iou": 0.7}
    }
    fitted = {"01": {"starter": calibration(15), "settings": {"M/5000": calibration(5)}}}
    return action, measured, fitted


def calibration(magnitude: float) -> Row:
    """Use a simple ascending series of ranked absolute errors."""
    return {
        "n": 8,
        "errors": {
            k: {"median_pp": 2, "max_pp": magnitude, "radii_pp": [3, 4, magnitude]}
            for k in ("low", "se")
        },
    }


def test_wrong_at_tolerance_and_charged_refusal() -> None:
    """A successful forced result may be withheld. The acquisition remains paid."""
    action, measured, fitted = sample()
    result = outcomes([action], measured, fitted)[0]
    assert result["issued"] is False
    assert result["miss"] is False
    assert result["dwell_us"] == pytest.approx(0.8)
    assert result["iou_actual"] == 0.7
    assert result["initial_error_pp"] == 17
    assert result["error_pp"] == 5
    with pytest.raises(ValueError, match="Unmatched"):
        outcomes([{**action, "fine_pct": 0}], measured, fitted)


def test_containment_and_risk_are_different() -> None:
    """A wide range can contain the target yet give zero coverage at a tight tolerance."""
    action, measured, fitted = sample()
    scored = outcomes([action], measured, fitted)
    first, second = uncertainty(scored, fitted)
    assert first["covered_2"]
    assert second["covered_2"]
    assert first["initial_check"] == "disagreement"
    assert not first["issue_by_radius"]
    assert second["issue_by_radius"]
    counts = intervals([first, second])
    abstaining, issuing = [r for r in counts if r["by"] == "all"]
    assert abstaining["median_width_pp"] == 30
    assert abstaining["wrong_issued"] is None
    assert abstaining["wrong_all"] == 0
    assert issuing["wrong_issued"] == 0
    assert issuing["issued"] == 1
    assert issuing["covered_1"] == 0
    assert issuing["covered_2"] == 1


def starter_pair() -> list[dict[str, str]]:
    """Make two reciprocal donors with four fields each and one three-point SE error."""
    return [
        {
            "fold": "01",
            "specimen": "AsCast" if i < 4 else "Q980_0h_WC",
            "roi": f"field {i}",
            "train": "1" if i < 4 else "0",
            "starter": "True",
            "low": "40",
            "coarse": "35",
            "truth": "41",
            "se": "44" if i == 7 else "41",
        }
        for i in range(8)
    ]


def test_scaling_uses_only_the_first_scan_and_training_errors() -> None:
    """A factor of 12.5 / 7.5 gives a five-point radius, accepted at equality."""
    action, measured, fitted = sample()
    scored = outcomes([action], measured, fitted)
    action = {**scored[0], "policy": "trained", "specimen": "Q980_9h_AC"}
    members = starter_pair()
    first, second, result = uncertainty([action], fitted, members)
    assert [first, second] == uncertainty([action], fitted)
    assert result["radius_pp"] == 5
    assert result["covered_2"]
    assert result["issue_by_radius"]
    assert result["support"] == 8
    assert result["median_pp"] == 0
    # Changing the reported SE value or reference cannot affect an initial scale.
    initial = {k: action[k] for k in ("fold", "specimen", "reader", "fine_pct", "coarse_pct")}
    assert scaled_error(initial, members)["max_pp"] == 5
    assert scaled_error({**initial, "coarse_pct": 42}, members)["max_pp"] == 2
    assert scaled_error({**initial, "reader": "low"}, members)["max_pp"] == pytest.approx(5 / 3)


def test_random_refusal_preserves_setting_counts() -> None:
    """One of two is wrong in panel A, while panel B releases both wrong estimates."""
    action, measured, fitted = sample()
    _, row = uncertainty(outcomes([action], measured, fitted), fitted)
    rows = [
        row,
        {**row, "miss": True, "issue_by_radius": False},
        {**row, "sem": "B", "miss": True},
        {**row, "sem": "B", "miss": True},
        {**row, "specimen": "D", "miss": True, "issue_by_radius": False},
    ]
    overall = next(group for group in intervals(rows) if group["by"] == "all")
    assert overall["issued"] == 3
    assert overall["wrong"] == 2
    assert overall["random_wrong"] == 2.5


@pytest.mark.parametrize(
    "alter", [{"train": "0"}, {"starter": "False"}, {"roi": "field 1"}, {"fold": "12"}]
)
def test_scaled_interval_requires_reciprocal_training_fields(alter: dict[str, str]) -> None:
    """A donor cannot come from its own fit, another setting or a duplicate field."""
    row, _, _ = sample()
    members = starter_pair()
    members[0].update(alter)
    with pytest.raises(ValueError, match="reciprocal"):
        scaled_error(row, members)
    with pytest.raises(ValueError, match="reciprocal"):
        scaled_error({**row, "specimen": "AsCast"}, starter_pair())
