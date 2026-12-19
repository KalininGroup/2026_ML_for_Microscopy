"""Verify the sequential alarm, selectable controls and billing with and without funds."""

from __future__ import annotations

import itertools
from decimal import Decimal
from typing import Any

import numpy as np
import pytest
import scale_sentinel as sp
from reliable_sem.core import Replay
from scale_sentinel_score import criterion, options

T = sp.PIXELS


@pytest.mark.parametrize("extreme", [0, T // 20, T - (T // 20), T])
def test_short_circuit(extreme: int) -> None:
    """An endpoint decision requires one evaluation on each of the two purchased views."""

    def read(_view: str, g: int) -> int:
        """Fail if the rule reads a second grid after an extreme estimate."""
        assert g == 512
        return extreme

    outcome = sp.decide("sentinel", read)
    assert outcome["purchased"] == 1
    assert outcome["issued"] == 0
    assert outcome["passes"] == 6


def test_strict_transition() -> None:
    """An interior disagreement never alters the fraction unless a second exposure is bought."""
    for x in (T // 20 + 1, T // 2, T - (T // 20) - 1):
        for d in (T // 10, T // 10 + 1):

            def read(name: str, g: int, x: int = x, d: int = d) -> int:
                """Return the chosen counts on either side of the warning threshold."""
                if name == sp.SE:
                    return T // 4
                return x if g == 512 else x + (d if x <= T // 2 else -d)

            outcome = sp.decide("sentinel", read)
            assert outcome["purchased"] == (10 * d > T)
            assert outcome["final512"] == (T // 4 if 10 * d > T else x)


def trial(log: list[str], budget: float) -> Replay:
    """Give the two exposures different prices and different image contents."""

    def image(_roi: str, view: str) -> np.ndarray:
        """Encode requested views in distinct synthetic frames."""
        log.append(view)
        return np.full((1024, 1024), int(view == sp.SE), np.uint8)

    e = {
        "roi": "one",
        "crop_yxhw": [0, 0, 1024, 1024],
        "views": {sp.BSE: {"dwell_s": 0.3e-6}, sp.SE: {"dwell_s": 0.5e-6}},
    }
    return Replay(e, image, budget=budget * T)


def test_selective() -> None:
    """A rechecked report always uses only the fine grid, including its locations."""

    def predict(im: np.ndarray, g: int) -> np.ndarray:
        """Produce the requested ratio of predicted foreground pixels."""
        data = np.zeros((g, g))
        if im[0, 0]:
            data[:, : g // 4 + int(g == 256)] = 1
        else:
            data[: g // (4 if g == 256 else 2)] = 1
        return data

    log: list[str] = []
    one = sp.measure(trial(log, 0.8), predict, "endpoint")
    assert log == [sp.BSE]
    assert one.fraction == 0.5
    log.clear()
    r = sp.measure(trial(log, 0.8), predict)
    assert log == [sp.BSE, sp.SE]
    assert r.fraction == 0.25
    assert r.audit["passes"] == 12
    assert r.mask is not None
    assert r.mask[:, :256].all()
    assert not r.mask[:, 256:].any()
    assert r.audit["cost_proxy"] == pytest.approx(0.8 * T)
    first, second = r.audit["steps"]
    assert first["gap_pp"] == 25
    assert first["action"] == "request SE"
    assert second["fine_pct"] == 25
    assert second["coarse_pct"] == 100 * 65 / 256
    assert second["reason"] == "no alarm"
    assert second["action"] == "issue"
    assert second["cumulative_us_per_pixel"] == pytest.approx(0.8)
    log.clear()
    no = sp.measure(trial(log, 0.79), predict)
    assert no.mask is no.fraction is None
    assert no.audit["blocked"]
    assert log == [sp.BSE]
    assert no.audit["passes"] == 6
    assert no.audit["steps"][0]["action"].startswith("withhold")


def test_skipped_grid_is_unknown() -> None:
    """An extreme result has no measured gap, including after rechecking SE."""

    def blank(_image: np.ndarray, side: int) -> np.ndarray:
        """Return no foreground without permitting unnecessary computation."""
        assert side == 512
        return np.zeros((side, side))

    calibration = {
        "specimens": ["A", "B"],
        "n": 8,
        "errors": {
            "low": {"median_pp": 1.5, "max_pp": 5.0},
            "se": {"median_pp": 3.0, "max_pp": 8.0},
        },
    }
    result = sp.measure(trial([], 0.8), blank, calibration=calibration)
    assert result.fraction is None
    first, second = result.audit["steps"]
    assert first["donor_errors"]["range_pct"] == [0, 5]
    assert second["donor_errors"]["range_pct"] == [0, 8]
    for step in (first, second):
        assert step["endpoint"] is True
        assert step["gap_pp"] is step["coarse_pct"] is None


def test_failed_second_check() -> None:
    """An unresolved dispute cannot be released. The additional exposure is still charged."""

    def predict(_im: np.ndarray, g: int) -> np.ndarray:
        """Return another extreme estimate to test withholding."""
        data = np.zeros((g, g))
        data[: g // (4 if g == 256 else 2)] = 1
        return data

    log: list[str] = []
    replay = trial(log, 1)
    r = sp.measure(replay, predict)
    assert r.audit["purchased"] == 1
    assert r.audit["issued"] == 0
    assert r.mask is r.fraction is None
    assert log == [sp.BSE, sp.SE]
    assert replay.cost == pytest.approx(T * 0.8)
    with pytest.raises(ValueError, match="fresh"):
        sp.measure(replay, predict)


def test_ties_and_prices() -> None:
    """Equal prices are exact. Fixed endpoint requests cannot be moved."""
    inputs = [
        ("a", 0, "0.3", "empty"),
        ("b", T // 4, "0.3", "conflict"),
        ("c", T // 8, "0.5", "interior"),
        ("d", T - T // 4, "0.3", "interior"),
        ("e", T // 2, "0.3", "interior"),
    ]
    rows = [
        {
            "case": name,
            "initial512": x,
            "extra": Decimal(p),
            "reason": reason,
            "purchased": int(reason != "interior"),
        }
        for name, x, p, reason in inputs
    ]
    general, closest = options(rows)
    assert general == [{"b"}, {"d"}, {"e"}]
    assert closest == [{"b"}, {"d"}]
    assert options(rows[:1]) == ([set()], [set()])


def test_criteria() -> None:
    """An unchanged aggregate or loss on either voltage cannot pass the test."""
    rows: list[dict[str, Any]] = []
    for i, (a, b, loss) in enumerate(itertools.product((-1, 0, 1), repeat=3)):
        for cohort, value in zip(("pairs", "match5", "match20"), (a + b, a, b), strict=True):
            rows.append(
                {
                    "library": str(i),
                    "specimen": "all",
                    "cohort": cohort,
                    "delta_loss": loss,
                    "delta_misses": value,
                }
            )
    result = criterion(rows)
    assert sum(result.values()) == 3


@pytest.mark.parametrize("value", [-1, T + 1])
def test_invalid(value: int) -> None:
    """A broken bank cannot manufacture an endpoint."""
    with pytest.raises(ValueError, match="Invalid"):
        sp.decide("sentinel", lambda _v, _g: value)
