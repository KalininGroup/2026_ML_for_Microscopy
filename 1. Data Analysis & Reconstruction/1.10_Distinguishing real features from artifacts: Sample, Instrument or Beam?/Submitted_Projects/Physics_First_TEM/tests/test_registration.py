"""Unit tests: sub-pixel registration to the stage log and the Poisson null test on synthetic data.

    python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sib.registration import chi2_int, chi2_int_map, fshift, masked_chi2, register_pair, stage_px  # noqa: E402

N, CPP, PIX = 112, 400.0, 1.0


def texture(seed, n=N):
    rng = np.random.default_rng(seed)
    t = gaussian_filter(rng.normal(size=(2 * n, 2 * n)), 3)
    t = 1 + 0.3 * t / t.std()
    return np.clip(t, 0.1, None)


def pair(shift, seed=0, change=None):
    """a = crop of the field; b = the field moved by -shift (so shifting b by `shift` recovers a); Poisson counts."""
    rng = np.random.default_rng(seed + 100)
    big = texture(seed)
    a = big[N // 2:N // 2 + N, N // 2:N // 2 + N]
    b = fshift(big, -shift[0], -shift[1])[N // 2:N // 2 + N, N // 2:N // 2 + N]
    if change is not None:
        b = b * change
    return rng.poisson(a * CPP).astype(float), rng.poisson(np.clip(b, 0, None) * CPP).astype(float)


def test_stage_px_convention():
    s = np.array([[0, 0], [0.1, 0.2], [0.3, -0.1]])  # nm, (x, y)
    p = stage_px(s, 1.0)  # 1 A per px -> 10 px per nm, returned as (dy, dx)
    assert np.allclose(p[1], [2.0, 1.0]) and np.allclose(p[2], [-1.0, 3.0])


@pytest.mark.parametrize("shift", [(3.3, -7.6), (-12.25, 4.5), (0.4, 0.0)])
def test_subpixel_registration_recovers_shift(shift):
    a, b = pair(np.array(shift), seed=1)
    logged = np.array(shift) + 0.3  # log error well inside the tolerance
    r = register_pair(a, b, logged, PIX)
    assert np.allclose(r.shift, shift, atol=0.15), r.shift
    assert 0.8 < r.chi2_best < 1.3  # same specimen up to shot noise -> chi2/px ~ 1


def test_null_test_detects_a_change():
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[:N, :N]
    blob = 1 + 0.5 * np.exp(-((yy - 60) ** 2 + (xx - 50) ** 2) / (2 * 6 ** 2))  # specimen change, not motion
    a, b = pair(np.array((2.0, 5.0)), seed=2, change=blob)
    r = register_pair(a, b, np.array((2.0, 5.0)), PIX)
    assert r.chi2_best > 1.5


def test_unlogged_drift_shows_as_residual():
    true = np.array((4.0, -3.0))
    a, b = pair(true, seed=3)
    r = register_pair(a, b, true + np.array((6.0, 0.0)), PIX, search_px=12)  # log says 6 px elsewhere
    assert np.hypot(*(r.far_shift - true)) <= 1.0  # the far optimum finds the true shift
    assert r.chi2_int_far < r.chi2_int_near


def test_fft_chi2_map_equals_direct():
    a, b = pair(np.array((3.0, 2.0)), seed=4)
    C = chi2_int_map(a, b)
    for dy, dx in [(3, 2), (0, 0), (-5, 7)]:
        direct = chi2_int(a, b, dy, dx)[0]
        assert np.isclose(C[dy + N - 1, dx + N - 1], direct, rtol=1e-6)


def test_trimmed_chi2_ignores_hot_pixels():
    a, b = pair(np.array((0.0, 0.0)), seed=6)
    b[10, 10] = b[50, 80] = 50 * CPP
    full, _ = masked_chi2(a, b, crop=4)
    trimmed, _ = masked_chi2(a, b, crop=4, trim=0.01)
    assert full > 2 and trimmed < 1.3
