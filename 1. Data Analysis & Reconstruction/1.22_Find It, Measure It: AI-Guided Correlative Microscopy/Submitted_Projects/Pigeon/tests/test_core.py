"""Unit tests for afmflow.core on small synthetic arrays (no dataset needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from afmflow import core  # noqa: E402

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- basic filters
def test_robust_z_ignores_outliers():
    a = RNG.normal(10.0, 2.0, 10_000)
    a[:50] = 1e6                                   # gross outliers
    z = core.robust_z(a)
    assert np.median(z[50:]) == pytest.approx(0.0, abs=0.05)
    assert np.std(z[50:]) == pytest.approx(1.0, abs=0.05)


def test_nan_gauss_keeps_constant_and_fills_small_holes():
    a = np.full((50, 50), 3.0)
    a[25, 25] = np.nan
    out = core.nan_gauss(a, 2)
    assert np.allclose(out, 3.0)                   # NaN pixel filled from neighbours


def test_extreme_returns_signed_dominant_tail():
    v = np.concatenate([np.zeros(1000), -np.full(100, 5.0), [np.nan]])
    assert core.extreme(v) < 0
    assert np.isnan(core.extreme(np.array([np.nan])))


def test_ncc_identical_anticorrelated_and_too_few_pixels():
    a = RNG.normal(size=(20, 20))
    assert core.ncc(a, a) == pytest.approx(1.0)
    assert core.ncc(a, -a) == pytest.approx(-1.0)
    assert np.isnan(core.ncc(a[:5, :5], a[:5, :5]))  # < 100 valid pixels


# ---------------------------------------------------------------- levelling and noise
def test_level_removes_tilted_plane_despite_a_bump():
    yy, xx = np.mgrid[0:128, 0:128]
    plane = 0.01 * xx - 0.02 * yy + 5.0
    z = plane.copy()
    z[60:70, 60:70] += 1.0                         # feature that must survive levelling
    lv, bg = core.level(z, order=1)
    assert np.allclose(bg, plane, atol=1e-6)
    assert np.median(lv) == pytest.approx(0.0, abs=1e-9)
    assert lv[65, 65] == pytest.approx(1.0, abs=1e-6)


def test_noise_from_pair_recovers_known_sigma():
    sigma = 0.005
    surface = RNG.normal(0, 0.1, (256, 256))
    trace = surface + RNG.normal(0, sigma, surface.shape)
    retrace = surface + RNG.normal(0, sigma, surface.shape)
    est, diff = core.noise_from_pair(trace, retrace)
    assert est == pytest.approx(sigma, rel=0.05)
    assert diff.shape == surface.shape


def test_noise_from_rows_on_smooth_surface():
    sigma = 0.004
    yy, xx = np.mgrid[0:256, 0:256]
    smooth = 0.05 * np.sin(xx / 40.0)              # constant along columns -> cancels in row diffs
    est = core.noise_from_rows(smooth + RNG.normal(0, sigma, smooth.shape))
    assert est == pytest.approx(sigma, rel=0.15)


def test_auto_crop_rows_finds_settling_band():
    z = RNG.normal(0, 0.001, (200, 100))
    z[:12] += 0.5                                  # scan-start settling artefact
    assert core.auto_crop_rows(z, noise_um=0.001) == 12
    assert core.auto_crop_rows(RNG.normal(0, 0.001, (200, 100)), noise_um=0.001) == 0


# ---------------------------------------------------------------- decision logic
@pytest.mark.parametrize("rz, zs, inside, expected", [
    (10.0, {"bsd": 8.0}, True, (1, 1)),            # relief + material  -> mixed
    (10.0, {"bsd": 1.0}, True, (1, 0)),            # relief only        -> shape
    (2.0, {"bsd": 8.0}, True, (0, 1)),             # material only      -> composition
    (2.0, {"bsd": 1.0}, True, (0, 0)),             # neither            -> flat or hidden
    (np.nan, {"bsd": 8.0}, True, (None, 1)),       # no AFM             -> not enough data
    (10.0, {"bsd": 8.0}, False, (1, None)),        # outside SEM/BSD
    (10.0, {"bsd": np.nan}, True, (1, None)),      # material channel all NaN
])
def test_conclude_flags(rz, zs, inside, expected):
    assert core.conclude(rz, zs, inside, RZ=6.0, thr={"bsd": 5.0}) == expected


def test_decision_matrix_covers_every_flag_combination():
    for key in [(r, m) for r in (0, 1, None) for m in (0, 1, None) if (r, m) != (None, None)]:
        label, action, priority = core.DECISION[key]
        assert label and action and 1 <= priority <= 5
    assert core.DECISION[(1, 1)][0] == "mixed" and core.DECISION[(1, 1)][2] == 1   # top priority


# ---------------------------------------------------------------- BSD geometry / registration helpers
def test_integrate_fc_recovers_surface_from_slopes():
    n, d = 128, 0.1
    yy, xx = np.mgrid[0:n, 0:n] * d
    h = np.exp(-((xx - 6.4) ** 2 + (yy - 6.4) ** 2) / 2.0)   # smooth Gaussian bump
    gy, gx = np.gradient(h, d)
    rec = core.integrate_fc(gx, gy, d, d)
    assert np.corrcoef(rec.ravel(), h.ravel())[0, 1] > 0.99


def test_ncc_map_and_prominence_locate_template():
    big = RNG.normal(size=(120, 120))
    tmpl = big[40:60, 70:90].copy()
    m = core._ncc_map(big, tmpl)
    peak, (i, j), prom = core._prominence(m)
    assert (i, j) == (40, 70)
    assert peak == pytest.approx(1.0, abs=1e-6)
    assert prom > 6.0                              # would be flagged as a clear match
