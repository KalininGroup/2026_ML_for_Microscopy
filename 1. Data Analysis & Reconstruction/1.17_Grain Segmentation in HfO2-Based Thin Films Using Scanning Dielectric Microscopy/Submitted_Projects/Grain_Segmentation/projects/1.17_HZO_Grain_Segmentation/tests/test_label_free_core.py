import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
from skimage.filters import sobel

from src.label_free import metrics as M, recon_basic as R, segmenters as S
from src.synthetic import benchmark as B

ROOT = Path(__file__).resolve().parents[1]


def test_s0_reproduces_frozen_v0_masks():
    from src.label_free import realdata as D
    run = ROOT / "results" / "phase_h_runs" / "physical_v1" / "masks"
    if not run.exists():
        pytest.skip("Phase H masks not present")
    for mod, d, m, p in [("SDM", "Forward", "HZO", "Position 2"), ("PFM", "Backward", "HZO", "Position 3")]:
        ref = tifffile.imread(run / f"{mod}_Z_Height__{d}" / f"{m}_{p.replace(' ', '_')}_watershed_s1_d9_min16.tiff")
        assert np.array_equal(S.s0_v0(D.load(m, p, mod, "Z", d) / 1000.0), ref)


def test_v0_parts_reproduce_s0_and_v0_values_unchanged_by_nm_scaling():
    img = B.generate(0)["forward"].astype(float)
    smooth, fg, mk = S.v0_parts(img)
    assert np.array_equal(S.watershed_from_parts(sobel(smooth), fg, mk), S.s0_v0(img))
    assert np.array_equal(S.s0_v0(img), S.s0_v0(img * 1000.0))     # percentile stretch: unit scaling has no effect


def test_boundary_f_perfect_and_shifted():
    gt = B.generate(1)["labels"]
    assert M.boundary_f(gt, gt, 0)["f"] == 1.0
    sh = np.roll(gt, 3, axis=1)
    assert M.boundary_f(sh, gt, 1)["f"] < M.boundary_f(sh, gt, 3)["f"]
    s = M.segmentation_scores(gt, gt)
    assert s["ari"] == pytest.approx(1.0) and s["count_ratio"] == 1.0 and s["median_diam_err_nm"] == 0


def test_r2_recovers_synthetic_lag_and_reduces_noise():
    d = B.generate(2, level="high")
    rec, info = R.r2_average(d["forward"].astype(float), d["backward"].astype(float))
    e0 = np.abs(d["forward"] - d["reference"])[8:-8, 8:-8].mean()
    e2 = np.abs(rec - d["reference"])[8:-8, 8:-8].mean()
    assert e2 < e0
    # registration absorbs the pure-translation synthetic lag
    assert abs(-info["reg_dx"] - d["params"]["lag_c_px"]) < 0.2 or abs(info["reg_dx"] - d["params"]["lag_c_px"]) < 0.2


def test_r1_removes_row_offsets_and_reliability_flags_injected_disagreement():
    d = B.generate(3)
    f = d["forward"].astype(float); f2 = f + np.arange(256)[:, None] * 0.01
    assert (R.r1_row_median(f2) - R.r1_row_median(f)).std() < 1e-9      # pure row offsets removed up to one constant
    fc, bc, c, sh, gx = R.lag_corrected_pair(f, d["backward"].astype(float))
    bad = bc.copy(); bad[100:110, 100:110] += 2.0
    z = R.reliability_z(fc, bad, 0.135)
    assert (z[100:110, 100:110] > 3).mean() > 0.9 and (z > 3).mean() < 0.01


def test_merge_small_reduces_region_count():
    img = B.generate(4)["forward"].astype(float)
    a = S.s0_v0(img); b = S.v3_size_prior(img, 0.5)
    assert len(M.region_areas(b)) <= len(M.region_areas(a))
    assert np.array_equal(S.v3_size_prior(img, 0.0), a)


def test_kmeans_and_gmm_and_tta_shapes():
    img = B.generate(5)["forward"].astype(float)
    for f in (S.s1_kmeans, S.s2_gmm, S.v1_tta):
        lab = f(img)
        assert lab.shape == img.shape and lab.max() > 0
        assert (M.region_areas(lab) >= 16).all()
