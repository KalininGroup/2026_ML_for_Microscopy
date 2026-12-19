"""Direct fraction estimates are metered scalars, with no claimed mask overlap."""

from __future__ import annotations

import numpy as np
import pytest
from direct_area import estimate, fraction, score
from field_replay import Replay
from measure import SIDE, Estimate
from score import summarize


@pytest.mark.parametrize("value", [-0.001, 1.01, np.inf, np.nan])
def test_bad_maps(value: float) -> None:
    """Reject an invalid pixel even if the global average looks plausible."""
    a = np.zeros((SIDE, SIDE), dtype=np.float64)
    a[0, 0] = value
    with pytest.raises(ValueError, match="Invalid probability"):
        fraction(a)


def test_soft_mass_identity() -> None:
    """A threshold tie contributes one hard cell and half a soft cell."""
    p = np.tile([0.0, 0.25, 0.5, 1.0], (SIDE, SIDE // 4))
    row = fraction(p)
    assert row["hard_fraction"] == 0.5
    assert row["prediction_fraction"] == 0.4375
    assert row["added_pp"] == 6.25
    assert row["subtracted_pp"] == 12.5
    assert row["soft_minus_hard_pp"] == -6.25


def test_scalar_without_iou() -> None:
    """The estimator sees no other view and exactly one price is reported."""
    entry = {
        "specimen": "example",
        "roi": "demo",
        "crop_yxhw": [0, 0, 1024, 1024],
        "views": {"bse_low": {"dwell_s": 0.3e-6}, "bse_high": {"dwell_s": 1e-5}},
    }

    def get(roi: str, view: str) -> np.ndarray:
        """Serve a synthetic image and count detector requests."""
        assert roi == "demo"
        assert view == "bse_low"
        return np.ones((1024, 1024), dtype=np.uint8)

    def predict(image: np.ndarray) -> Estimate:
        """Convert the fixed outputs into an area estimate."""
        return Estimate.from_outputs(image, np.full((3, SIDE, SIDE), 0.25, dtype=np.float32))

    stream = Replay(entry, get)
    out = estimate(entry, stream, predict)
    assert stream.requested == ["bse_low"]
    assert out["cost_proxy"] == 0.3 * 1024**2
    assert out["prediction_fraction"] == 0.25
    assert "reference_fraction" not in out
    with pytest.raises(ValueError, match="new replay"):
        estimate(entry, stream, predict)
    refs = {"demo": np.array([0, 0, 0, 1])}
    report = score([out], refs)
    assert report[0]["hard_wrong"]
    assert not report[0]["wrong_stop"]
    assert report[0]["iou"] is None
    summary = summarize(report, 5)["direct_area"]
    assert summary["mae_pp"] == 0
    assert summary["iou"] is None
    with pytest.raises(ValueError, match="scalar report"):
        score([{**out, "prediction_fraction": 0.5}], refs)
