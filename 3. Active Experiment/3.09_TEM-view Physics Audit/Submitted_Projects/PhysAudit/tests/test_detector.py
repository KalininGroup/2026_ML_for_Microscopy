"""Known-answer tests for the detector/dose extractors (measures_detector)."""

import math

import numpy as np
import pytest
from scipy import ndimage

from mic3.audit import measures_detector as D


def _object(n=224, seed=0):
    rng = np.random.default_rng(seed)
    obj = 1 + 0.3 * ndimage.gaussian_filter(rng.standard_normal((n, n)), 3)
    return np.clip(obj, 0.2, None)


@pytest.mark.parametrize("n_e", [1.0, 12.8, 128.0])
def test_noise_excess_factor_poisson_is_one(n_e):
    rng = np.random.default_rng(1)
    ideal = _object()
    noisy = rng.poisson(ideal * n_e) / n_e
    r = D.noise_excess_factor(noisy, ideal, n_e)
    assert r["F"] == pytest.approx(1.0, abs=0.03)


def test_noise_excess_factor_dqe_and_zero():
    rng = np.random.default_rng(2)
    ideal, n_e, dqe = _object(), 20.0, 0.5
    noisy = ideal + rng.standard_normal(ideal.shape) * np.sqrt(ideal / (n_e * dqe))
    assert D.noise_excess_factor(noisy, ideal, n_e)["F"] == pytest.approx(1 / math.sqrt(dqe), rel=0.03)
    assert D.noise_excess_factor(ideal, ideal, n_e)["F"] == 0.0


def test_pair_excess_factor_independent_vs_frozen():
    rng = np.random.default_rng(3)
    ideal, n_e = _object(), 10.0
    a = rng.poisson(ideal * n_e) / n_e
    b = rng.poisson(ideal * n_e) / n_e
    assert D.pair_excess_factor(a, b, n_e)["F"] == pytest.approx(1.0, abs=0.03)
    r = D.pair_excess_factor(a, a.copy(), n_e)
    assert r["F"] == 0.0 and r["identical"]


def test_varmean_slope_poisson_additive_none():
    rng = np.random.default_rng(4)
    ideal = np.exp(2 * (_object() - 1))  # ~1 decade of intensity
    assert D.poisson_varmean_slope(rng.poisson(ideal * 50) / 50, ideal)["slope"] == pytest.approx(1.0, abs=0.1)
    add = ideal + 0.05 * rng.standard_normal(ideal.shape)
    assert abs(D.poisson_varmean_slope(add, ideal)["slope"]) < 0.15
    r = D.poisson_varmean_slope(ideal, ideal)
    assert r["slope"] == 0.0 and r["no_noise"]


def test_nps_ratio_white_vs_blurred():
    rng = np.random.default_rng(5)
    w = rng.standard_normal((256, 256))
    assert D.nps_band_ratio(w)["ratio"] == pytest.approx(1.0, abs=0.08)
    b = ndimage.gaussian_filter(w, 1.0)  # PSF sigma 1 px: MTF(0.85 Nyq)^2 ~ exp(-4 pi^2 0.425^2) ~ 8e-4
    assert D.nps_band_ratio(b)["ratio"] < 0.01
    assert math.isnan(D.nps_band_ratio(np.zeros((64, 64)))["ratio"])


def test_paired_frame_check_uses_selected_array():
    from mic3.audit.measures import compute
    from mic3.instrument.client import Acquisition

    cube = np.arange(64, dtype=float).reshape(2, 2, 4, 4)
    one = Acquisition({"datacube": cube, "virtual_image": cube.sum(axis=(2, 3))}, {}, "4d")
    two = Acquisition({k: v.copy() for k, v in one.arrays.items()}, {}, "4d")
    two.arrays["datacube"][0, 0, 0, :2] = [1, 0]
    raw = compute("paired_frame_changed", one, two, {"array": "datacube"})
    derived = compute("paired_frame_changed", one, two, {"array": "virtual_image"})
    assert raw.value == 1 and raw.extras["changed"] == 2 and derived.value == 0
    two.arrays["datacube"][0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compute("paired_frame_changed", one, two, {"array": "datacube"})
