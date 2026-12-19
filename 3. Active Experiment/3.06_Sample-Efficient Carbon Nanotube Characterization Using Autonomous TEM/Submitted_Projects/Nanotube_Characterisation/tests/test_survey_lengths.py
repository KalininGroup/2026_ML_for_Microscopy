"""Tests for survey-frame length tracing (review recommendation 5)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solution"))

from measure import survey_lengths


def _frame_with_streak(n=200, x0=40, x1=160, row=100, value=-120.0, noise=4.0, seed=0):
    """Bright background with a dark horizontal streak (a tube) across [x0, x1]."""
    rng = np.random.default_rng(seed)
    img = 1700.0 + rng.normal(0, noise, (n, n))
    img[row - 1:row + 2, x0:x1] += value
    return img


def test_detects_a_straight_streak():
    pixel_nm = 3.0
    img = _frame_with_streak()
    segs = survey_lengths(img, pixel_nm, min_length_nm=40.0)
    assert segs, "expected to trace the streak"
    longest = max(segs, key=lambda s: s["length_nm"])
    # 120 px * 3 nm ~ 360 nm, allow generous tolerance for the ridge filter.
    assert 200 < longest["length_nm"] < 500
    assert abs(longest["angle_deg"] - 0.0) < 20 or abs(longest["angle_deg"] - 180) < 20


def test_edge_streak_is_censored():
    pixel_nm = 3.0
    # Streak running to the right frame edge -> censored.
    img = _frame_with_streak(x0=40, x1=199)
    segs = survey_lengths(img, pixel_nm, min_length_nm=40.0)
    assert segs
    assert any(s["censored"] for s in segs)


def test_interior_streak_not_censored():
    pixel_nm = 3.0
    img = _frame_with_streak(x0=70, x1=130, row=100)
    segs = survey_lengths(img, pixel_nm, min_length_nm=40.0)
    assert segs
    longest = max(segs, key=lambda s: s["length_nm"])
    assert longest["censored"] is False


def test_blank_frame_returns_nothing():
    rng = np.random.default_rng(1)
    img = 1700.0 + rng.normal(0, 4.0, (200, 200))
    assert survey_lengths(img, 3.0, min_length_nm=40.0) == []


def test_round_blob_rejected():
    # A round dark disc is not a tube and should be filtered by elongation.
    n = 200
    yy, xx = np.indices((n, n))
    img = 1700.0 * np.ones((n, n))
    img[(yy - 100) ** 2 + (xx - 100) ** 2 < 15 ** 2] -= 120
    segs = survey_lengths(img, 3.0, min_length_nm=40.0)
    assert segs == []
