"""Verify the endpoint-only competitor and the two-path acquisition decomposition."""

from __future__ import annotations

from itertools import product
from typing import Any

import pytest
import scale_single as single
import scale_single_score as score
from scale_map import CELLS


def episode() -> dict[str, Any]:
    """Two rates produce numerically distinguishable acquisition bills."""
    return {
        "identifier": "field",
        "specimen": "Q980_9h_AC",
        "views": {
            "bse_low": {"file_id": 1, "dwell_s": 0.3e-6},
            "se_low": {"file_id": 2, "dwell_s": 0.5e-6},
        },
    }


@pytest.mark.parametrize("side", [256, 512])
@pytest.mark.parametrize("value", [0, CELLS // 20, CELLS - CELLS // 20, CELLS])
def test_one_prediction_per_exposure(side: int, value: int) -> None:
    """A pure-compatible input only incurs a second pass set when SE is bought."""
    calls = []

    def get(view: str, g: int) -> int:
        """Record one model evaluation for each paid observation."""
        calls.append((view, g))
        return value if view == "bse" else CELLS // 3

    r = single.decide(episode(), side, "extended", get)
    assert calls == [("bse", side), ("se", side)]
    assert int(r["purchased"]) == 1
    assert float(r["paid_us"]) == 0.8
    assert r["passes"] == 6
    assert r["issued"] == 1


@pytest.mark.parametrize("value", [CELLS // 20 + 1, CELLS - CELLS // 20 - 1, CELLS // 2])
def test_interior_does_not_spend(value: int) -> None:
    """The absent model and unbought view are inaccessible."""

    def get(view: str, g: int) -> int:
        """Reject a call for the second detector after an interior reading."""
        assert view == "bse"
        assert g == 512
        return value

    r = single.decide(episode(), 512, "extended", get)
    assert r["purchased"] == 0
    assert float(r["paid_us"]) == 0.3
    assert r["passes"] == 3


def test_recheck_does_not_refund() -> None:
    """Two extreme reports on the second detector remain flagged after payment."""
    r = single.decide(
        episode(), 256, "extended", lambda view, _side: 0 if view == "bse" else CELLS
    )
    assert r["issued"] == 0
    assert float(r["paid_us"]) == 0.8


def test_pure_compatibility_implies_single_alert() -> None:
    """Every two-grid-only request arises from disagreement."""
    for a, b in product([0, 5, 6, 9, 10, 42, 92, 95, 96, 100], repeat=2):

        def read(_: str, side: int, lo: int = a, hi: int = b) -> int:
            """Provide the two counts used to assess compatibility."""
            return (lo if side == 256 else hi) * CELLS // 100

        x = single.decide(episode(), 0, "extended", read)
        y = single.decide(episode(), 512, "extended", read)
        if x["purchased"] and not y["purchased"]:
            assert x["reason"] == "conflict"


def test_changes_add_in_every_binary_table() -> None:
    """Check all four possible gain terms and the exchange of the two interventions."""
    for a, b, c, d in product([0, 1], repeat=4):
        order, amount = score.split(a, b, c, d)
        assert score.split(a, c, b, d) == (amount, order)
        assert order + amount == a - d
        if a == b and c == d:
            assert order == 0


def test_only_dwell_can_block_a_substitute() -> None:
    """A tie on the three error criteria still fails if the bill rises on one panel."""
    rows = [
        {
            "cohort": cohort,
            "specimen": "all",
            "rule": "extended",
            "side": side,
            "mae": 2.1,
            "misses": 1,
            "worst": 6,
            "dwell": 1 + int(side == 256 and cohort == "starter"),
        }
        for cohort, side in product(("starter", "stress"), single.METHODS)
    ]
    result = score.criterion(rows)
    assert result == {
        "256": {"starter": False, "stress": True},
        "512": {"starter": True, "stress": True},
    }
