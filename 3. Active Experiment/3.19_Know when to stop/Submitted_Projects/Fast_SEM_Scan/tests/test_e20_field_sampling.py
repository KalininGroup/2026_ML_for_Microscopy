"""E20: the ImageRep re-implementation on synthetic masks with a known answer (no field data needed),
and the crop bookkeeping on the real labels when they are present."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import e20_field_sampling as E  # noqa: E402

N = 1024


def smooth_field(seed: int, blur_px: float) -> np.ndarray:
    """Gaussian-blurred white noise on a periodic 1024 x 1024 grid (blur standard deviation blur_px)."""
    f = np.fft.fft2(np.random.default_rng(seed).normal(size=(N, N)))
    ky, kx = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing="ij")
    return np.real(np.fft.ifft2(f * np.exp(-2 * (math.pi * blur_px) ** 2 * (kx ** 2 + ky ** 2))))


def test_periodic_tpc_matches_brute_force_on_a_small_mask():
    rng = np.random.default_rng(1)
    m = rng.random((10, 12)) < 0.4
    tpc, dist, vol = E.periodic_tpc(m)
    lim = 5
    assert tpc.shape == (2 * lim + 1, 2 * lim + 1) and tpc[lim, lim] == pytest.approx(m.mean())
    for dy, dx in ((1, 0), (0, 3), (-2, 4), (5, -5), (-5, 5)):
        brute = np.mean(m & np.roll(np.roll(m, -dy, 0), -dx, 1))
        assert tpc[lim + dy, lim + dx] == pytest.approx(brute)
    assert dist[lim, lim] == 0 and vol[lim, lim] == 1 and vol[0, 0] == pytest.approx((10 - 5) * (12 - 5) / 120)


def test_iid_pixels_give_the_bernoulli_error():
    m = np.random.default_rng(2).random((N, N)) < 0.3
    e = E.imagerep(m)
    true = math.sqrt(0.3 * 0.7 / m.size)
    assert e["estimable"] and e["r0"] == 100
    assert 0.7 < e["sigma"] / true < 1.4 and 0.5 < e["cls"] < 1.5


def test_sigma_agrees_with_the_spread_over_independent_fields():
    """12 independent fields of one structure, one common threshold: the SD of their fractions against
    ImageRep's sigma from single fields."""
    g = [smooth_field(100 + k, 8.0) for k in range(12)]  # correlation length far below the field size
    thr = np.quantile(np.concatenate([x.ravel()[::97] for x in g]), 0.7)
    masks = [x > thr for x in g]
    emp = float(np.std([mk.mean() for mk in masks], ddof=1))
    est = [E.imagerep(mk) for mk in masks]
    assert all(e["estimable"] and e["r0"] == 100 for e in est)
    pred = float(np.sqrt(np.mean([e["sigma"] ** 2 for e in est])))
    assert 0.6 < pred / emp < 1.6  # 11 degrees of freedom: the empirical SD is itself known to about +-40 %


def test_interval_without_model_error_is_the_normal_one():
    lo, hi = E.prediction_interval(0.3, 0.01, 1e-6)
    assert 0.3 - lo == pytest.approx(1.96 * 0.01, abs=0.05 * 0.01) and hi - 0.3 == pytest.approx(1.96 * 0.01, abs=0.05 * 0.01)
    lo2, _ = E.prediction_interval(0.3, 0.01, E.model_error(N * N))
    assert 0.3 - lo2 > 0.3 - lo  # the model error widens it
    assert E.model_error(400 * 400) == pytest.approx(0.279, abs=0.002)  # the paper's 27.9 % for a 400^2 image


def test_fields_needed_scales_with_the_square_of_the_half_width():
    assert E.fields_needed(0.025, 0.025) == 1 and E.fields_needed(0.05, 0.025) == 4 and E.fields_needed(0.051, 0.025) == 5
    assert E.fields_needed(0.01, 0.05) == 1


def test_not_estimable_and_small_images_refused():
    assert not E.imagerep(np.zeros((N, N), bool))["estimable"]
    with pytest.raises(ValueError):
        E.imagerep(np.zeros((1000, 1000), bool))


def test_judge_counts_misses_and_rms():
    import pandas as pd

    z = np.r_[np.full(20, 1.0), [3.0, 3.0, 3.0]]
    v = pd.DataFrame({"z": z, "covered": np.abs(z) <= 1.96, "estimable": True})
    j = E.judge(v)
    assert j["misses"] == 3 and j["rms_z"] == pytest.approx(math.sqrt((20 + 27) / 23))
    assert not j["holds"]  # 3 misses pass, but RMS 1.43 is above 1.287
    assert j["p_4_or_more_misses_at_95"] == pytest.approx(0.0258, abs=0.0005)
    assert j["rms_band_from_chi2"][0] == pytest.approx(0.713, abs=0.001) and j["rms_band_from_chi2"][1] == pytest.approx(1.287, abs=0.001)


def test_standard_crop_cut_from_the_full_frame_is_the_processed_label():
    if not (ROOT / "data/processed_full/labels").exists():
        pytest.skip("needs data/processed_full")
    proc, _ = E.regions()
    roi = sorted(proc)[0]
    c = E.label_crops(roi, proc)  # raises if the crop differs from data/processed
    assert c["std"].shape == (E.CROP, E.CROP)
    if "left" in c:
        assert c["left"].shape == c["right"].shape == (E.CROP, E.CROP)
