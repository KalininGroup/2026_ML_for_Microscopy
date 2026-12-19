"""Tests for Block 2 physics-texture features and leak-free multi-view segmenter."""

import numpy as np

from reliable_sem.features import (
    CROSS_FEATURE_NAMES,
    FEATURE_NAMES,
    combine_view_features,
    extract_view_features,
)
from reliable_sem.models import MultiViewSegmenter, postprocess_mask


def test_extract_view_features_shape_and_finiteness():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    feats, names, meta = extract_view_features(img, downsample=2)
    assert feats.shape == (64, 64, len(FEATURE_NAMES))
    assert len(names) == len(FEATURE_NAMES)
    assert np.all(np.isfinite(feats))
    assert meta["noise_sigma_full"] > 0


def test_combine_view_features_cross_detector_channels():
    rng = np.random.default_rng(1)
    f_bse, _, _ = extract_view_features(rng.integers(0, 256, (64, 64), dtype=np.uint8), downsample=2)
    f_se, _, _ = extract_view_features(rng.integers(0, 256, (64, 64), dtype=np.uint8), downsample=2)
    single, single_names = combine_view_features({"bse_low": f_bse}, ("bse_low",))
    paired, paired_names = combine_view_features(
        {"bse_low": f_bse, "se_low": f_se}, ("bse_low", "se_low")
    )
    assert single.shape[-1] == len(FEATURE_NAMES)
    assert len(single_names) == len(FEATURE_NAMES)
    assert paired.shape[-1] == 2 * len(FEATURE_NAMES) + len(CROSS_FEATURE_NAMES)
    assert len(paired_names) == paired.shape[-1]


def test_postprocess_mask_cleans_specks_and_holes():
    prob = np.zeros((100, 100), dtype=np.float32)
    # Large island 30x30 = 900 px with a small 3x3 hole = 9 px
    prob[20:50, 20:50] = 0.9
    prob[34:37, 34:37] = 0.1
    # Small speck 4x4 = 16 px
    prob[80:84, 80:84] = 0.9
    cleaned = postprocess_mask(prob, threshold=0.5, min_area=100, hole_area=50)
    assert cleaned[35, 35]  # hole filled
    assert not cleaned[82, 82]  # speck removed

    # Degenerate all-zero / all-one cases should not crash
    assert not postprocess_mask(np.zeros((32, 32), dtype=np.float32)).any()
    assert postprocess_mask(np.ones((32, 32), dtype=np.float32)).all()


def test_multiview_segmenter_specimen_isolation_and_determinism():
    rng = np.random.default_rng(7)
    regions = []
    images = {}
    labels = {}
    for spec in ("S1", "S2", "S3"):
        for k in range(2):
            roi = f"{spec}_R{k}"
            regions.append({"roi": roi, "specimen": spec})
            lbl = np.zeros((64, 64), dtype=bool)
            lbl[16:48, 16:48] = True
            labels[roi] = lbl
            for v in ("bse_low", "se_low"):
                base = rng.normal(180, 12, size=(64, 64))
                base[lbl] -= 60.0
                images[(roi, v)] = np.clip(base, 0, 255).astype(np.uint8)

    train_regs = [r for r in regions if r["specimen"] != "S3"]
    test_reg = [r for r in regions if r["specimen"] == "S3"][0]

    m1 = MultiViewSegmenter(
        views=("bse_low", "se_low"),
        backbone="logreg",
        downsample=2,
        n_samples_per_roi=500,
        min_area=20,
        hole_area=20,
        seed=42,
    ).fit(train_regs, lambda roi, v: images[(roi, v)], lambda roi: labels[roi])

    m2 = MultiViewSegmenter(
        views=("bse_low", "se_low"),
        backbone="logreg",
        downsample=2,
        n_samples_per_roi=500,
        min_area=20,
        hole_area=20,
        seed=42,
    ).fit(train_regs, lambda roi, v: images[(roi, v)], lambda roi: labels[roi])

    assert "S3" not in m1.training_specimens
    p1 = m1.predict({v: images[(test_reg["roi"], v)] for v in ("bse_low", "se_low")})
    p2 = m2.predict({v: images[(test_reg["roi"], v)] for v in ("bse_low", "se_low")})
    assert p1.prob_map.shape == (64, 64)
    assert 0.0 <= p1.fraction <= 1.0
    assert np.allclose(p1.prob_map, p2.prob_map)
    assert p1.fraction > 0.15


def test_ensemble_backbone_outputs_valid_probs_and_diagnostics():
    rng = np.random.default_rng(11)
    regions, images, labels = [], {}, {}
    for spec in ("S1", "S2"):
        roi = f"{spec}_R0"
        regions.append({"roi": roi, "specimen": spec})
        lbl = np.zeros((64, 64), dtype=bool)
        lbl[16:48, 16:48] = True
        labels[roi] = lbl
        base = rng.normal(185, 10, size=(64, 64))
        base[lbl] -= 60.0
        images[(roi, "bse_low")] = np.clip(base, 0, 255).astype(np.uint8)

    ens1 = MultiViewSegmenter(
        views=("bse_low",),
        backbone="ensemble",
        downsample=2,
        n_samples_per_roi=400,
        tune_threshold=False,
        min_area=20,
        hole_area=20,
        seed=42,
    ).fit(regions, lambda r, v: images[(r, v)], lambda r: labels[r])
    ens2 = MultiViewSegmenter(
        views=("bse_low",),
        backbone="ensemble",
        downsample=2,
        n_samples_per_roi=400,
        tune_threshold=False,
        min_area=20,
        hole_area=20,
        seed=42,
    ).fit(regions, lambda r, v: images[(r, v)], lambda r: labels[r])

    p1 = ens1.predict({"bse_low": images[("S1_R0", "bse_low")]})
    p2 = ens2.predict({"bse_low": images[("S1_R0", "bse_low")]})
    assert np.allclose(p1.prob_map, p2.prob_map)
    assert np.all((p1.prob_map >= 0.0) & (p1.prob_map <= 1.0))
    assert p1.uncertainty_stats["calib_band_pp"] >= 0.0
    assert p1.uncertainty_stats["model_disagree_pp"] >= 0.0
