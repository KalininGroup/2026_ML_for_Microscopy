"""Falsify the training-only selection, residual intervals and charged abstentions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import stop
from common import SAMPLES
from reliable_sem.core import Replay
from scale_calibration import error_summary, estimate
from scale_workflow import BSE, PIXELS, SE

Row = dict[str, Any]


def donors() -> list[Row]:
    """Two training specimens, one large disagreement helped only by using both sensors."""
    return [
        {
            "specimen": SAMPLES[i // 4],
            "train": str(1 - i // 4),
            "fold": "01",
            "roi": f"field{i}",
            "sem": "M",
            "voltage": 5000,
            "truth": 35,
            "low": 54 if i == 0 else 35,
            "coarse": 29 if i == 0 else 35,
            "extra_us": 0.3,
            "both": 36,
            "se": 12,
        }
        for i in range(8)
    ]


def test_reciprocal_group() -> None:
    """One reader choice must work on both donor specimens and survive reordering."""
    rows = donors()
    rule = estimate("01", rows)
    assert rule == estimate("01", rows[::-1])
    assert rule["range"]["paid"] == "both"
    assert rule["range"]["gap_pp"] == 100
    assert rule["gap"]["gap_pp"] == 10
    assert rule["gap"]["donor_misses"] == 0
    assert rule["errors"]["low"]["max_pp"] == 19
    assert rule["errors"]["low"]["median_pp"] == 0


@pytest.mark.parametrize(
    ("key", "changed"),
    [("train", "0"), ("train", "12"), ("specimen", SAMPLES[2]), ("roi", "field2"), ("sem", "N")],
)
def test_foreign_membership(key: str, changed: str) -> None:
    """Neither an in-sample, duplicated nor a foreign field can estimate risk."""
    rows = donors()
    rows[0][key] = changed
    with pytest.raises(ValueError, match="reciprocal"):
        estimate("01", rows)


def test_donor_ranks() -> None:
    """The maximum is a descriptive limit even when support falls below eight."""
    assert error_summary(list(range(8)))["radii_pp"] == [4, 6, 7]
    assert error_summary([1.5, 0.1, 0.5])["radii_pp"] == [0.5, 1.5, 1.5]


def test_coincident_thresholds() -> None:
    """The range includes its endpoints and the gap must exceed its threshold."""
    rule = {"lower_pct": 5, "upper_pct": 95, "gap_pp": 10}
    assert stop.reason(5, 15, rule) == "no alarm"
    assert stop.reason(95, 85, rule) == "no alarm"
    assert stop.reason(4, 14, rule) == "outside training range"
    assert stop.reason(94, 83, rule) == "grid disagreement"


def observe(budget: float, visits: list[str]) -> Replay:
    """An acquisition costs 0.3 microseconds per registered pixel."""
    episode = {
        "roi": "held out",
        "crop_yxhw": [0, 0, 1024, 1024],
        "views": {BSE: {"dwell_s": 0.3e-6}, SE: {"dwell_s": 0.3e-6}},
    }

    def get(_roi: str, view: str) -> np.ndarray:
        """Supply the requested detector alone."""
        visits.append(view)
        return np.full((1024, 1024), view == SE, dtype=np.uint8)

    return Replay(episode, get, budget=budget * PIXELS)


def model(frame: np.ndarray, grid: int) -> np.ndarray:
    """Half the first image is positive. One quarter of the paid image is positive."""
    result = np.full((grid, grid), 0.25)
    result[: grid // (4 if frame[0, 0] else 2)] = 0.75
    return result


def test_replay() -> None:
    """An exact probability tie counts as positive, and the second image is billed."""
    visits: list[str] = []
    fit = estimate("01", donors())
    a = stop.measure(observe(0.6, visits), model, fit, limit_pp=5)
    assert visits == [BSE, SE]
    assert a.fraction == 0.5
    assert a.mask is not None
    assert a.mask.mean() == a.fraction
    assert a.audit["steps"][-1]["reader"] == "both"
    assert a.audit["dwell_us_per_pixel"] == pytest.approx(0.6)
    assert a.audit["passes"] == 9
    fit["range"]["paid"] = "se"
    b = stop.measure(observe(0.6, []), model, fit, limit_pp=5)
    assert b.fraction is b.mask is None
    assert b.audit["dwell_us_per_pixel"] == pytest.approx(0.6)
    c = stop.measure(observe(0.6, []), model, fit)
    assert c.fraction == 0.25


@pytest.mark.parametrize("paid", ["se", "both"])
@pytest.mark.parametrize("radius", [4.9, 5.0, 5.01])
def test_precheck_can_only_skip_an_unreportable_second_reading(paid: str, radius: float) -> None:
    """The decision uses the preselected reader, even if the other one would pass."""
    fit = estimate("01", donors())
    fit["range"]["paid"] = paid
    fit["errors"][paid]["max_pp"] = radius
    fit["errors"]["se" if paid == "both" else "both"]["max_pp"] = 0 if radius > 5 else 50
    fit["errors"]["low"]["max_pp"] = 50
    old = stop.measure(observe(0.6, []), model, fit, limit_pp=5)

    visits: list[str] = []
    now = stop.measure(observe(0.6, visits), model, fit, limit_pp=5, check_before_purchase=True)
    assert old.fraction == now.fraction
    assert old.audit["issued"] == now.audit["issued"] == int(radius <= 5)
    assert old.audit["purchased"] == 1
    assert now.audit["skipped"] == int(radius > 5)
    assert not now.audit["blocked"]
    if radius > 5:
        assert visits == [BSE]
        assert old.mask is now.mask is None
        assert now.audit["passes"] == 6
        assert now.audit["steps"][-1]["proposed_radius_pp"] == radius
        assert now.audit["dwell_us_per_pixel"] == pytest.approx(0.3)
    else:
        assert visits == [BSE, SE]
        assert now.mask is not None
        np.testing.assert_array_equal(old.mask, now.mask)
        assert old.audit["steps"] == now.audit["steps"]


def test_no_early_rejection_without_a_cutoff_or_a_request() -> None:
    """A spending limit and an unreportable reading are different reasons to stop."""
    fit = estimate("01", donors())
    with pytest.raises(ValueError, match="cutoff"):
        stop.measure(observe(0.6, []), model, fit, check_before_purchase=True)
    blocked = stop.measure(observe(0.3, []), model, fit, limit_pp=5, check_before_purchase=True)
    assert blocked.audit["blocked"]
    assert not blocked.audit["skipped"]
    fit["range"].update(lower_pct=0, upper_pct=100)
    first = stop.measure(observe(0.6, []), model, fit, limit_pp=5, check_before_purchase=True)
    assert not first.audit["blocked"]
    assert not first.audit["skipped"]
    assert not first.audit["purchased"]


def test_budget_or_support_withholds() -> None:
    """A missing budget cannot reveal SE, and low training support can block a report."""
    fit = estimate("01", donors())
    visits: list[str] = []
    a = stop.measure(observe(0.5, visits), model, fit)
    assert a.audit["blocked"] == 1
    assert a.fraction is None
    assert visits == [BSE]
    b = stop.measure(observe(0.6, []), model, fit, use_range=False, limit_pp=5)
    assert b.audit["purchased"] == 0
    assert b.fraction is None
    assert b.audit["blocked"] == 0


@pytest.mark.parametrize("fill", [float("nan"), -0.02, 1.01])
def test_invalid_reading(fill: float) -> None:
    """An invalid probability cannot become a plausible zero-area measurement."""
    visits: list[str] = []
    with pytest.raises(ValueError, match="Invalid probability"):
        stop.measure(
            observe(0.6, visits), lambda _, n: np.full((n, n), fill), estimate("01", donors())
        )
    assert visits == [BSE]
