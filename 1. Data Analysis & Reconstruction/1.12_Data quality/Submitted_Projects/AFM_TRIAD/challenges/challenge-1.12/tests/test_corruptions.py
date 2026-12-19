"""Tests for controlled corruptions: definitions, determinism, severity ordering."""
from __future__ import annotations

import numpy as np
import pytest

from afm_quality.corruptions import CORRUPTION_KINDS, corrupt_pair, corruption_seed
from afm_quality.engine import assess_pair
from conftest import make_pair


RQ = 0.35


def _pair():
    F, B, truth = make_pair(n=192, seed=5, noise=0.02)
    from afm_quality.preprocessing import plane_detrend
    return plane_detrend(F), plane_detrend(B)


def test_unknown_kind_raises():
    F, B = _pair()
    with pytest.raises(ValueError):
        corrupt_pair(F, B, "blurring", 1.0, RQ, seed=1)
    assert "noise" in CORRUPTION_KINDS and "blur" in CORRUPTION_KINDS and "shared_stripe" in CORRUPTION_KINDS


def test_noise_magnitude_and_independence():
    F, B = _pair()
    Fc, Bc, info = corrupt_pair(F, B, "noise", 0.5, RQ, seed=42)
    assert info["added_sigma_per_direction_nm"] == pytest.approx(0.5 * RQ)
    # difference from clean has the requested std and is uncorrelated between F and B
    dF = Fc - F
    dB = Bc - B
    assert dF.std() == pytest.approx(0.5 * RQ, rel=0.06)
    assert dB.std() == pytest.approx(0.5 * RQ, rel=0.06)
    assert abs(np.corrcoef(dF.ravel(), dB.ravel())[0, 1]) < 0.05


def test_row_offsets_add_constant_per_row_independently():
    F, B = _pair()
    Fc, Bc, info = corrupt_pair(F, B, "row_offsets", 0.2, RQ, seed=43)
    dF = Fc - F
    dB = Bc - B
    assert np.allclose(dF, dF[:, :1])   # constant along each row
    assert np.allclose(dB, dB[:, :1])
    row_sigma = dF[:, 0].std()
    assert row_sigma == pytest.approx(0.2 * RQ, rel=0.15)
    assert np.corrcoef(dF[:, 0], dB[:, 0])[0, 1] < 0.4  # independent directions


def test_row_gain_multiplies_rows_lognormally():
    F, B = _pair()
    Fc, Bc, info = corrupt_pair(F, B, "row_gain", 0.2, RQ, seed=44)
    mask = np.abs(F) > 0.05
    ratio_F = np.where(mask, Fc / np.where(mask, F, 1.0), np.nan)
    row_const = np.nanmax(np.abs(ratio_F - np.nanmedian(ratio_F, axis=1, keepdims=True)), axis=1)
    assert np.nanmax(row_const) < 1e-9
    assert info["gain_F_min"] > 0 and info["gain_F_max"] > 1.0
    assert not np.allclose(Fc, F)


def test_spikes_density_and_amplitude():
    F, B = _pair()
    n = F.size
    Fc, Bc, info = corrupt_pair(F, B, "spikes_density", 1e-3, RQ, seed=45, amplitude_rq=8.0)
    assert info["n_spikes"] == int(round(1e-3 * n))
    dF = Fc - F
    dB = Bc - B
    touched_F = np.count_nonzero(np.abs(dF) > 0)
    touched_B = np.count_nonzero(np.abs(dB) > 0)
    assert touched_F + touched_B == info["n_spikes"]
    assert touched_F == info["n_spikes_F"] and touched_B == info["n_spikes_B"]
    vals = np.concatenate([dF[np.abs(dF) > 0], dB[np.abs(dB) > 0]])
    assert np.allclose(np.abs(vals), 8.0 * RQ)  # each spike is a single-pixel step of fixed amplitude
    Fc2, Bc2, info2 = corrupt_pair(F, B, "spikes_amplitude", 4.0, RQ, seed=45, density=1e-3)
    assert info2["n_spikes"] == info["n_spikes"]
    assert info2["spike_amplitude_nm"] == pytest.approx(4.0 * RQ)
    # spikes never land on the same pixel in both channels
    both = (np.abs(Fc2 - F) > 0) & (np.abs(Bc2 - B) > 0)
    assert not both.any()


def test_blur_attenuates_high_frequency_detail():
    F, B = _pair()
    Fc0, Bc0, _ = corrupt_pair(F, B, "blur", 0.0, RQ, seed=None)
    assert np.allclose(Fc0, F) and np.allclose(Bc0, B)
    Fc, Bc, info = corrupt_pair(F, B, "blur", 3.0, RQ, seed=None)
    assert info["sigma_px"] == 3.0
    lap_clean = np.var(F[1:-1, 1:-1] * 4 - F[:-2, 1:-1] - F[2:, 1:-1] - F[1:-1, :-2] - F[1:-1, 2:])
    lap_blur = np.var(Fc[1:-1, 1:-1] * 4 - Fc[:-2, 1:-1] - Fc[2:, 1:-1] - Fc[1:-1, :-2] - Fc[1:-1, 2:])
    assert lap_blur < 0.25 * lap_clean
    with pytest.raises(ValueError):
        corrupt_pair(F, B, "blur", -1.0, RQ, seed=None)


def test_shared_stripe_is_identical_in_both_directions():
    F, B = _pair()
    Fc, Bc, info = corrupt_pair(F, B, "shared_stripe", 0.2, RQ, seed=46)
    f_row = np.sum(F[1], axis=0)
    fc_row = np.sum(Fc[1], axis=0)
    bc_row = np.sum(Bc[1], axis=0)
    b_row = np.sum(B[1], axis=0)
    if abs(f_row) > 1e-6 and abs(b_row) > 1e-6:
        assert fc_row / f_row == pytest.approx(bc_row / b_row, rel=1e-9)
    assert not np.allclose(Fc, F)


def test_corruption_determinism_and_seed_rule():
    F, B = _pair()
    a = corrupt_pair(F, B, "noise", 1.0, RQ, seed=123)
    b = corrupt_pair(F, B, "noise", 1.0, RQ, seed=123)
    c = corrupt_pair(F, B, "noise", 1.0, RQ, seed=124)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])
    assert corruption_seed(20261117, 3, 0, 2) == 20261117 + 3 * 100003 + 2 * 7
    assert corruption_seed(20261117, 0, 1, 0) != corruption_seed(20261117, 0, 0, 1)
    with pytest.raises(ValueError):
        corrupt_pair(F, B, "noise", 1.0, RQ, seed=None)


def test_corruptions_do_not_mutate_inputs_and_validate():
    F, B = _pair()
    F0, B0 = F.copy(), B.copy()
    for kind in ["noise", "row_offsets", "row_gain", "spikes_density", "blur", "shared_stripe"]:
        corrupt_pair(F, B, kind, 0.1, RQ, seed=5, amplitude_rq=8.0)
    assert np.array_equal(F, F0) and np.array_equal(B, B0)
    with pytest.raises(ValueError):
        corrupt_pair(F, B[:-1], "noise", 1.0, RQ, seed=1)
    with pytest.raises(ValueError):
        corrupt_pair(F, B, "noise", 1.0, 0.0, seed=1)


def test_known_behavior_detected_by_engine_on_synthetic_pair(cfg, cal):
    """Noise, offsets, spikes, blur and shared stripe behave as designed on a known synthetic pair."""
    F, B, truth = make_pair(n=224, seed=21, noise=0.025)
    clean = assess_pair(F, B, config=cfg, calibration=cal)
    rq = clean["features"]["Rq_T_nm"]
    from afm_quality.preprocessing import plane_detrend
    Fd, Bd = plane_detrend(F), plane_detrend(B)

    noisy = assess_pair(*corrupt_pair(Fd, Bd, "noise", 1.5, rq, seed=31)[:2], config=cfg, calibration=cal)
    assert noisy["score"] < clean["score"]
    assert noisy["subscores"]["noise"] < clean["subscores"]["noise"]
    assert noisy["subscores"]["consistency"] < clean["subscores"]["consistency"]
    assert noisy["subscores"]["detail"] == pytest.approx(clean["subscores"]["detail"], rel=0.06)

    offs = assess_pair(*corrupt_pair(Fd, Bd, "row_offsets", 0.3, rq, seed=32)[:2], config=cfg, calibration=cal)
    assert offs["score"] < clean["score"]
    assert offs["subscores"]["line"] < 0.6 * clean["subscores"]["line"]
    assert offs["features"]["row_offset_excess_nm"] > 3.0 * clean["features"]["row_offset_excess_nm"]

    gain = assess_pair(*corrupt_pair(Fd, Bd, "row_gain", 0.3, rq, seed=33)[:2], config=cfg, calibration=cal)
    assert gain["score"] < clean["score"] and gain["subscores"]["line"] < clean["subscores"]["line"]

    spike_pair = corrupt_pair(Fd, Bd, "spikes_density", 1e-3, rq, seed=34, amplitude_rq=8.0)[:2]
    spikes = assess_pair(*spike_pair, config=cfg, calibration=cal)
    assert spikes["features"]["spike_fraction"] > 5e-4
    assert spikes["subscores"]["line"] < 0.5 * clean["subscores"]["line"]
    assert spikes["score"] < clean["score"]

    # sub-threshold spikes (0.25 Rq) should not trip the 6-sigma outlier channel
    tiny = assess_pair(*corrupt_pair(Fd, Bd, "spikes_density", 1e-3, rq, seed=35, amplitude_rq=0.25)[:2],
                       config=cfg, calibration=cal)
    assert tiny["features"]["spike_fraction"] == 0.0
    assert tiny["score"] == pytest.approx(clean["score"], rel=0.02)

    # blur: sub-scores move in opposite directions; heavy blur destroys detail
    blur1 = assess_pair(*corrupt_pair(Fd, Bd, "blur", 1.0, rq, seed=None)[:2], config=cfg, calibration=cal)
    blur6 = assess_pair(*corrupt_pair(Fd, Bd, "blur", 6.0, rq, seed=None)[:2], config=cfg, calibration=cal)
    assert blur6["subscores"]["detail"] < blur1["subscores"]["detail"] < clean["subscores"]["detail"]
    assert blur6["subscores"]["noise"] > clean["subscores"]["noise"]
    assert blur6["subscores"]["consistency"] > clean["subscores"]["consistency"]
    assert blur6["score"] < clean["score"]
    assert blur6["features"]["spike_fraction"] == 0.0

    # mild blur on a clean low-noise pair keeps most detail (small detail loss, higher consistency)
    assert blur1["subscores"]["detail"] > 0.75 * clean["subscores"]["detail"]

    # a stripe shared by both directions at mild gamma is (by design) not strongly penalised
    shared = assess_pair(*corrupt_pair(Fd, Bd, "shared_stripe", 0.1, rq, seed=36)[:2], config=cfg, calibration=cal)
    assert shared["score"] > clean["score"] - 0.06 * clean["score"]
