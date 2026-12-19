"""Engine API tests: schema, symmetry, validation, warnings, input variants."""
from __future__ import annotations

import json

import numpy as np
import pytest

from afm_quality import CORRUPTION_KINDS, assess_image, assess_pair, corrupt_image, evaluate, explain_score
from afm_quality.engine import load_nhf_pair
from conftest import make_pair


def test_result_schema_and_ranges(cfg, cal):
    F, B, _ = make_pair(n=192, seed=3, noise=0.02)
    res = assess_pair(F, B, config=cfg, calibration=cal)
    for key in ("score", "subscores", "features", "baselines", "weights", "calibration_used", "warnings", "meta"):
        assert key in res
    assert 0.0 <= res["score"] <= 100.0
    assert set(res["subscores"]) == {"detail", "noise", "line", "consistency"}
    for v in res["subscores"].values():
        assert 0.0 <= v <= 100.0
    assert abs(sum(res["weights"].values()) - 1.0) < 1e-9
    for k in ("coh_mid_nm", "coh_coarse_nm", "genuine_detail_nm", "noise_sigma_nm",
              "row_offset_excess_nm", "col_offset_excess_nm", "spike_fraction", "ncc_mid",
              "ncc_coarse", "ncc_full_detrended", "Rq_T_nm", "lapvar_T_nm2", "brenner_T_nm2", "snr_Rq"):
        assert k in res["features"] and np.isfinite(res["features"][k])
    for k in ("raw_Proposed_Q", "oriented_Rq_smoothness", "raw_Rq_smoothness", "raw_Laplacian_variance",
              "raw_Brenner_gradient", "raw_SNR_Rq", "oriented_SNR_Rq", "oriented_Laplacian_variance",
              "oriented_Brenner_gradient"):
        assert k in res["baselines"]
    assert res["baselines"]["oriented_Rq_smoothness"] == -res["baselines"]["raw_Rq_smoothness"]
    assert res["baselines"]["raw_Rq_smoothness"] == res["features"]["Rq_T_nm"]
    assert res["baselines"]["raw_SNR_Rq"] == res["features"]["snr_Rq"]
    assert res["baselines"]["raw_Proposed_Q"] == res["score"]
    assert res["warnings"] == []
    text = explain_score(res)
    assert "Quality score Q" in text and "Consistency" in text


def test_swapping_forward_and_backward_is_symmetric(cfg, cal):
    F, B, _ = make_pair(n=192, seed=4, noise=0.02)
    r1 = assess_pair(F, B, config=cfg, calibration=cal)
    r2 = assess_pair(B, F, config=cfg, calibration=cal)
    assert r1["score"] == pytest.approx(r2["score"], abs=1e-9)
    for k in r1["subscores"]:
        assert r1["subscores"][k] == pytest.approx(r2["subscores"][k], abs=1e-9)
    for k in ("coh_mid_nm", "noise_sigma_nm", "row_offset_excess_nm", "col_offset_excess_nm", "ncc_mid"):
        assert r1["features"][k] == pytest.approx(r2["features"][k], abs=1e-9)


def test_scores_invariant_to_added_plane_tilt_and_offset(cfg, cal):
    F, B, _ = make_pair(n=192, seed=5, noise=0.02, tilt=False)
    r1 = assess_pair(F, B, config=cfg, calibration=cal)
    yy, xx = np.mgrid[0:192, 0:192]
    r2 = assess_pair(F + 500.0 - 0.03 * xx + 0.02 * yy, B + 500.0 + 0.04 * xx - 0.01 * yy, config=cfg, calibration=cal)
    assert r1["score"] == pytest.approx(r2["score"], rel=1e-6, abs=1e-5)
    assert r1["features"]["ncc_mid"] == pytest.approx(r2["features"]["ncc_mid"], abs=1e-6)


def test_flipped_backward_is_penalised(cfg, cal):
    """Orientation safety: an incorrectly aligned pair loses consistency and detail."""
    F, B, _ = make_pair(n=192, seed=6, noise=0.02)
    good = assess_pair(F, B, config=cfg, calibration=cal)
    bad = assess_pair(F, B[::-1, :], config=cfg, calibration=cal)
    assert bad["features"]["ncc_mid"] < 0.5
    assert bad["subscores"]["consistency"] < 0.6 * good["subscores"]["consistency"]
    assert bad["score"] < 0.5 * good["score"]


def test_degenerate_pairs(cfg, cal):
    n = 96
    # identical constant images: no detail, no noise, perfect agreement
    r_const = assess_pair(np.full((n, n), 5.0), np.full((n, n), 5.0), config=cfg, calibration=cal)
    assert r_const["subscores"]["detail"] < 1.0
    assert "very_low_midband_detail" in r_const["warnings"] or "very_low_reproducible_detail" in r_const["warnings"]
    assert r_const["score"] < 10.0
    # pure independent noise: no coherent detail, low consistency
    rng = np.random.default_rng(0)
    r_noise = assess_pair(rng.normal(size=(n, n)), rng.normal(size=(n, n)), config=cfg, calibration=cal)
    # pure independent noise: coherent estimator is near zero apart from a small
    # positive finite-sample floor (sqrt of a zero-mean covariance estimate)
    assert r_noise["features"]["genuine_detail_nm"] < 0.06
    assert r_noise["features"]["ncc_mid"] < 0.05
    assert r_noise["score"] < 5.0
    assert "no_reproducible_midband_signal_ncc<=0" in r_noise["warnings"] or r_noise["subscores"]["consistency"] <= 1.0


def test_nonfinite_values_are_replaced_with_warning(cfg, cal):
    F, B, _ = make_pair(n=160, seed=7, noise=0.02)
    F = F.copy()
    F[10, 10] = np.nan
    F[20, 30] = np.inf
    res = assess_pair(F, B, config=cfg, calibration=cal)
    assert res["features"]["n_nonfinite_replaced"] == 2
    assert any(w.startswith("nonfinite_pixels_replaced=2") for w in res["warnings"])
    assert 0.0 <= res["score"] <= 100.0


def test_input_validation(cfg, cal):
    F, B, _ = make_pair(n=96, seed=8, noise=0.02)
    with pytest.raises(ValueError):
        assess_pair(F, B[:-1], config=cfg, calibration=cal)
    with pytest.raises(ValueError):
        assess_pair(np.zeros((20, 20)), np.zeros((20, 20)), config=cfg, calibration=cal)
    with pytest.raises(ValueError):
        assess_pair(F[0], B[0], config=cfg, calibration=cal)
    with pytest.raises((TypeError, ValueError)):
        assess_pair("not-an-array", B, config=cfg, calibration=cal)


def test_input_variants_tuple_dict_and_image_like(cfg, cal):
    F, B, _ = make_pair(n=128, seed=9, noise=0.02)
    r_tuple = assess_pair(F, B, config=cfg, calibration=cal)
    r_dict = assess_image({"forward": F, "backward": B, "source": "synthetic"}, config=cfg, calibration=cal)
    assert r_dict["score"] == pytest.approx(r_tuple["score"])
    assert r_dict["meta"]["source"] == "synthetic"

    class FakeImage:
        def __init__(self, f, b):
            self.forward = {"Topography": f * 1e-9}
            self.backward = {"Topography": b * 1e-9}
            self.units = {"Topography": "m"}
            self.shape = f.shape
            self.path = "fake.nhf"
            self.params = {}
    r_obj = assess_image(FakeImage(F, B), config=cfg, calibration=cal)
    assert r_obj["score"] == pytest.approx(r_tuple["score"], rel=1e-9)
    assert r_obj["meta"]["raw_unit"] == "m" and r_obj["meta"]["unit_scale_to_nm"] == 1e9


def test_bad_extension_and_missing_file(cfg, cal, tmp_path):
    with pytest.raises(ValueError):
        assess_image(str(tmp_path / "foo.txt"), config=cfg, calibration=cal)
    with pytest.raises(FileNotFoundError):
        assess_image(str(tmp_path / "missing.nhf"), config=cfg, calibration=cal)


def test_corrupt_image_alias_and_config_override(cfg, cal):
    F, B, _ = make_pair(n=128, seed=10, noise=0.02)
    Fc, Bc, info = corrupt_image(F, B, "noise", 1.0, 0.3, seed=1)
    assert info["kind"] == "noise" and Fc.shape == F.shape
    r_default = assess_pair(F, B, config=cfg, calibration=cal)
    r_spiky = assess_pair(F, B, config={**cfg, "spike_threshold_sigma": 1.0}, calibration=cal)
    assert r_spiky["subscores"]["line"] < r_default["subscores"]["line"]
    assert callable(evaluate)
