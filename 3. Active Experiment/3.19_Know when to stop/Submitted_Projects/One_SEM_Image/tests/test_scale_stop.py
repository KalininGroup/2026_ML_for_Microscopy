"""Falsify the one-field rule with correct midpoints, shared bias and mixed prices."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
import scale_stop_score as scorer
from common import SAMPLES
from controller import HIGH, LOW, SE
from field_replay import Replay
from scale_map import BASE, CELLS, Surface
from scale_stop import ACTIONS, decide, reading

if TYPE_CHECKING:
    from scale_map import MapBank

Row = dict[str, Any]


class _Bank:
    """Encode two initial masses in an input byte, with a controllable fallback outcome."""

    def __init__(self) -> None:
        """Start with an empty history of model calls."""
        self.events: list[tuple[str, int]] = []

    def get(self, image: np.ndarray, train: int, side: int) -> Surface:
        """Record the grid request and return a matched prediction."""
        assert train == side
        code = int(image[0, 0])
        self.events.append((SE if code >= 10 else LOW, train))
        row = code % 10
        frac = 0.25
        if row in (0, 1) and train != BASE:
            frac = 0.5
        if code >= 10 and row != 1:
            frac = 0.375
        p = np.full((3, side, side), 0.05 if code >= 10 else 0.3, dtype=np.float32)
        p[:, : int(frac * side)] = 0.95 if code >= 10 else 0.7
        return Surface.from_outputs(p, side)


def _region(i: int, j: int) -> Row:
    """Build one synthetic region with a known acquisition menu."""
    roi = SAMPLES[j] + "_" + str(i)
    time = (3 + i % 2 * 2) * 1e-7
    return {
        "roi": roi,
        "specimen": SAMPLES[j],
        "identifier": roi,
        "crop_yxhw": [0, 0, 1024, 1024],
        "sem": "Example",
        "voltage": 5000,
        "views": {LOW: {"dwell_s": time}, SE: {"dwell_s": time}, HIGH: {"dwell_s": 1e-5}},
    }


def _load(roi: str, view: str) -> np.ndarray:
    """Encode the requested exposure in a constant frame."""
    assert view in (LOW, SE)
    return np.full((1024, 1024), int(roi[-1]) + 10 * (view == SE), dtype=np.uint8)


def test_disagreement_is_not_an_error_bound() -> None:
    """An exactly correct midpoint can disagree strongly, and consensus can be wrong."""
    assert reading(0.20, 0.32) == pytest.approx((0.26, 6.0))
    assert reading(0.20, 0.20) == pytest.approx((0.2, 0.0))
    assert reading(0, 0.1) == pytest.approx((0.05, 5.0))
    for a, b, y in itertools.product(range(9), repeat=3):
        m, r = reading(a / 8, b / 8)
        assert max(abs(a / 8 - y / 8), abs(b / 8 - y / 8)) * 100 == 100 * abs(m - y / 8) + r
    for invalid in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="fraction"):
            reading(invalid, 0.25)


@pytest.mark.parametrize(
    ("i", "buy", "issue"), [(0, True, True), (1, True, False), (2, False, True)]
)
def test_only_paid_cues(i: int, *, buy: bool, issue: bool) -> None:
    """Pay once for both scales, even if the second exposure fails the terminal check."""
    bank = _Bank()
    stream = Replay(_region(i, 0), _load)
    result = decide(stream, cast("MapBank", bank))
    assert result["purchase"] is buy
    assert result["accepted"] is issue
    assert stream.requested == ([LOW, SE] if buy else [LOW])
    assert bank.events[:2] == [(LOW, 256), (LOW, 512)]
    assert {v for v, _ in bank.events} == set(stream.requested)
    assert result["cost_proxy"] / CELLS == pytest.approx((0.3 + i % 2 * 0.2) * (1 + buy))
    with pytest.raises(ValueError, match="unobserved"):
        decide(stream, cast("MapBank", bank))


def _example() -> tuple[list[Row], list[list[Row]]]:
    """Create and score all synthetic regions for a controlled comparison."""
    groups = [[_region(i, j) for i in range(4)] for j in range(3)]
    before = []
    truth = {}
    for group in groups:
        for i, e in enumerate(group):
            truth[e["roi"]] = (0.375, 0.40, 0.375, 0.25)[i]
            for action in ACTIONS:
                rec = decide(Replay(e, _load), cast("MapBank", _Bank()), action)
                before.append(
                    {
                        **e,
                        **rec,
                        "case": e["identifier"],
                        "fold": "train",
                        "simultaneous_us": e["views"][LOW]["dwell_s"] * 1e6,
                    }
                )
    return scorer.score_fields(before, truth), groups


def test_allocation_and_abstention() -> None:
    """Four equivalent purchases per panel, including one abstention with no refund."""
    rows, groups = _example()
    output = scorer.tabulate(rows, standard=True)
    stats = {r["policy"]: r for r in output if r["specimen"] == "macro"}
    initial = stats["first_forced"]
    assert initial["misses_flagged"] == 0
    assert initial["misses_unflagged"] == 3
    assert initial["both_wrong_unflagged"] == 3
    check = stats["conflict_selective"]
    assert check["issued"] == 9
    assert check["withheld"] == 3
    assert check["misses_issued"] == 3
    assert check["wrong_stop_fraction_of_all"] == 0.25
    assert check["wrong_stop_fraction_of_accepted"] == pytest.approx(1 / 3)
    assert check["dwell_us"] == pytest.approx(0.6)
    panels, avg, brute = scorer.assignments(rows, groups, standard=True)
    assert len(panels) == 6
    assert len(brute) == 128
    assert all(r["placements"] == 64 for r in avg)
    assert all(r["dwell_us"] == pytest.approx(0.6) for r in brute)
    match = next(r for r in avg if r["mode"] == "forced")
    assert match["uniform_wrong"] == 3
    assert match["wrong"] == 3
    # Buying SE on a low-disagreement case can move a correct report out of tolerance.
    assert stats["both_forced"]["induced"] == 3
    assert stats["both_forced"]["rescued"] == 3
    assert stats["conflict_forced"]["rescued"] == 0
    assert stats["conflict_forced"]["induced"] == 0
    _, stress, choices = scorer.assignments(rows, groups, standard=False)
    assert not choices
    assert stress[0]["forced_field_uniform_pp"] == pytest.approx(match["uniform_mae_pp"])
    assert stress[0]["forced_field_mae_pp"] == pytest.approx(match["mae_pp"])


def test_undefined_error() -> None:
    """Any empty comparison is visible when conditional errors are considered."""
    entries = [
        {
            "policy": "test",
            "specimen": SAMPLES[0],
            "accepted": False,
            "error_pp": 9.0,
            "wrong": False,
            "iou": None,
            "cost_proxy": CELLS * 0.3,
        }
    ]
    empty = scorer.rates_for(entries)
    assert empty["mae_pp"] is None
    assert empty["empty_groups"] == 1
    assert empty["coverage"] == 0
    assert empty["wrong_stop_fraction_of_accepted"] is None
    assert empty["wrong_stop_fraction_of_all"] == 0
    result = scorer.placement_summary(empty, [empty])
    assert result["as_good"] is None
    assert result["uniform_mae_pp"] is None
    assert result["defined"] == 0
    assert scorer.mean_if_defined([1.0, None]) is None
