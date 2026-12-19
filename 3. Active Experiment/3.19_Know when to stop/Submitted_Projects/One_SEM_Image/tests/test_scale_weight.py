"""Check detector weighting against direct thresholding, including tied and opposing changes."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import scale_weight as w
from common import SAMPLES


@pytest.mark.parametrize("size", [1, 18, 128])
def test_literal_mix(size: int) -> None:
    """Compare every location to the explicit float64 probability mixture."""
    r = np.random.default_rng(size)
    a, b = r.random((2, size, size), dtype=np.float32)
    a.flat[0] = b.flat[0] = 0.5
    packed = w.encode(a, b)
    count = w.counts(packed)
    for k in range(101):
        expected = (a.astype(np.float64) * (100 - k) + b.astype(np.float64) * k) >= 50
        assert np.array_equal(expected, w.decision(packed, k))
        assert count[k] == int(expected.sum())


def test_nonmonotone_and_tie() -> None:
    """The two directional transitions reach different decisions exactly at half."""
    a = np.array([[0, 1, 0.5, 0.5]], np.float32)
    b = np.array([[1, 0, 0, 0.5]], np.float32)
    code = w.encode(a, b)
    assert code.tolist() == [[-50, 51, 1, 101]]
    assert list(w.counts(code)[[0, 1, 49, 50, 51, 100]]) == [3, 2, 2, 3, 2, 2]


@pytest.mark.parametrize("x", [-1.0, 1.1, np.nan])
def test_probability_contract(x: float) -> None:
    """Corrupt or missing probabilities cannot silently become background."""
    a = np.array([[x]], np.float32)
    with pytest.raises(ValueError, match="probability"):
        w.encode(a, a)


def make(i: int, sem: str, kv: int, roi: str) -> dict[str, Any]:
    """Make one training-only observation under the other specimen's fitted model."""
    return {
        "train": str(1 - i),
        "fold": "01",
        "specimen": SAMPLES[i],
        "sem": sem,
        "voltage": kv,
        "roi": roi,
        "truth": 0,
        "counts": [0] * 101,
    }


def test_balance_and_fallback() -> None:
    """Duplicate measurements cannot change the weight assigned to a specimen or field."""
    pool = [
        make(0, "A", 5, "x"),
        make(0, "B", 5, "x"),
        make(0, "A", 20, "y"),
        make(1, "B", 5, "z"),
    ]
    assert w.field_weights(pool) == [
        Fraction(1, 8),
        Fraction(1, 8),
        Fraction(1, 4),
        Fraction(1, 2),
    ]
    assert w.donors("01", pool, "setting", "A", 5) == ("voltage", [pool[i] for i in [0, 1, 3]])
    assert w.donors("01", pool, "setting", "B", 5) == ("setting", [pool[1], pool[3]])
    assert w.donors("01", pool, "setting", "A", 20) == ("global", pool)


def test_forbid_specimen_leakage() -> None:
    """Training membership cannot include the target or its own calibration source."""
    a, b = make(0, "A", 5, "x"), make(1, "A", 5, "y")
    for field in ({"train": "0"}, {"train": "2"}, {"fold": "12"}, {"specimen": SAMPLES[2]}):
        with pytest.raises(ValueError, match="Contaminated"):
            w.donors("01", [{**a, **field}, b], "setting", "A", 5)


def test_loss_order() -> None:
    """A single over-tolerance field loses even if the MAE is smaller."""
    a, b = make(0, "A", 5, "x"), make(1, "A", 5, "y")
    a["counts"][50] = w.CELLS // 20 + 1
    for i in [0, 100]:
        a["counts"][i] = b["counts"][i] = w.CELLS // 20
    assert w.choose([a, b], (100, 50, 0)) == (0, 0, Fraction(w.CELLS // 20 * 100, w.CELLS))
    assert w.choose([a, b], tuple(range(101))) == (49, 0, 0)
    a["counts"][50] = 0
    assert w.choose([a, b], tuple(range(101))) == (50, 0, 0)
