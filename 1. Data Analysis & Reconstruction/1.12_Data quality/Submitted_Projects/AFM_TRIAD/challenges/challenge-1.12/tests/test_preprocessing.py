"""Tests for preprocessing helpers: plane removal, band-pass, correlation, orientation."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from afm_quality.evaluation import orientation_audit
from afm_quality.preprocessing import (bandpass, fill_nonfinite, mad_std, pearson_ncc,
                                       plane_detrend, trim_margin)
from conftest import make_pair, synthetic_texture


def _lstsq_plane(z):
    r, c = z.shape
    yy, xx = np.mgrid[0:r, 0:c]
    A = np.column_stack([np.ones(r * c), xx.ravel(), yy.ravel()])
    coef, *_ = np.linalg.lstsq(A, z.ravel(), rcond=None)
    return z - (A @ coef).reshape(z.shape)


def test_plane_detrend_matches_lstsq_on_rectangular_grid():
    rng = np.random.default_rng(3)
    r, c = 37, 53
    z = rng.normal(size=(r, c)) + 5.0 + 0.3 * np.arange(c)[None, :] - 0.2 * np.arange(r)[:, None]
    assert np.allclose(plane_detrend(z), _lstsq_plane(z), atol=1e-9)


def test_plane_detrend_preserves_detail_and_removes_plane():
    rng = np.random.default_rng(4)
    detail = rng.normal(size=(64, 64)) * 0.3
    yy, xx = np.mgrid[0:64, 0:64]
    plane = 10.0 - 0.4 * xx + 0.25 * yy
    out = plane_detrend(detail + plane)
    # adding any plane does not change the detrended result
    assert np.allclose(out, plane_detrend(detail), atol=1e-9)
    # repeated detrending is idempotent; residual has zero mean and zero x/y correlation
    assert np.allclose(plane_detrend(out), out, atol=1e-9)
    assert abs(out.mean()) < 1e-10
    assert abs((out * (xx - xx.mean())).sum()) < 1e-8
    assert abs((out * (yy - yy.mean())).sum()) < 1e-8


def test_plane_detrend_handles_nonfinite_pixels():
    rng = np.random.default_rng(5)
    z = rng.normal(size=(40, 40)) + 0.1 * np.arange(40)[None, :]
    z[3, 4] = np.nan
    out = plane_detrend(z)
    assert np.isnan(out[3, 4])
    assert np.isfinite(out[~np.isnan(out)]).all()


def test_bandpass_kills_plane_and_constant_but_keeps_texture():
    n = 96
    yy, xx = np.mgrid[0:n, 0:n]
    plane = 3.0 + 0.2 * xx - 0.1 * yy
    # a linear ramp is removed in the interior (reflecting boundaries create edge effects only)
    bp_plane = trim_margin(bandpass(plane, 1.0, 4.0), 16)
    assert np.abs(bp_plane).max() < 1e-6
    assert np.abs(trim_margin(bandpass(np.full((n, n), 3.0), 1.0, 4.0), 16)).max() < 1e-9
    tex = synthetic_texture(n, amp_mid=0.12, amp_coarse=0.0, amp_rows=0.0)
    bp_tex = trim_margin(bandpass(tex, 1.0, 4.0), 12)
    assert bp_tex.std() > 0.5 * trim_margin(tex, 12).std()


def test_pearson_ncc_properties():
    rng = np.random.default_rng(6)
    a = rng.normal(size=(50, 60))
    b = 2.5 * a + 1.0
    assert abs(pearson_ncc(a, b) - 1.0) < 1e-12
    assert abs(pearson_ncc(a, a[::-1, :]) - pearson_ncc(a[::-1, :], a)) < 1e-12
    c = rng.normal(size=(50, 60))
    assert abs(pearson_ncc(a, c)) < 0.2
    assert pearson_ncc(np.ones((5, 5)), np.ones((5, 5))) == 0.0


def test_mad_std_matches_gaussian_sigma():
    rng = np.random.default_rng(7)
    x = rng.normal(2.0, 0.5, size=200_000)
    assert abs(mad_std(x) - 0.5) < 0.01


def test_trim_margin_and_fill_nonfinite():
    a = np.arange(400, dtype=float).reshape(20, 20)
    t = trim_margin(a, 2)
    assert t.shape == (16, 16) and t[0, 0] == 42.0
    b = a.copy()
    b[0, 0] = np.nan
    (out, nb, flag) = fill_nonfinite([b, a])
    assert nb == 1 and flag and out[0][0, 0] == 200.0  # median of finite pixels 1..399
    with pytest.raises(ValueError):
        trim_margin(np.zeros((20, 20)), 12)


def test_orientation_audit_identifies_geometric_transform():
    F, B, truth = make_pair(n=160, seed=9, noise=0.02)
    assert orientation_audit(F, B, margin=12)["best_orientation_by_band"] == "same"
    assert orientation_audit(F, B[::-1, :], margin=12)["best_orientation_by_band"] == "flip_rows"
    assert orientation_audit(F, B[:, ::-1], margin=12)["best_orientation_by_band"] == "flip_cols"
    assert orientation_audit(F, B[::-1, ::-1], margin=12)["best_orientation_by_band"] == "flip_both"
    assert orientation_audit(F, B.T, margin=12)["best_orientation_by_band"] == "transpose"


def test_orientation_matters_for_ncc_and_smooth_symmetry_is_empirical():
    F, B, truth = make_pair(n=160, seed=12, noise=0.02)
    oa = orientation_audit(F, B, margin=12)
    assert oa["ncc_mid_same"] > 0.9
    assert oa["ncc_mid_flip_rows"] < 0.2
    assert oa["ncc_full_detrended_same"] if "ncc_full_detrended_same" in oa else True
    assert oa["corr_detrended_same"] > oa["corr_detrended_flip_rows"]
