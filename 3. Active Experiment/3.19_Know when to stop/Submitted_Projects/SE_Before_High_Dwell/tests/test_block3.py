"""Tests for Block 3 epistemic uncertainty, Replay sequential controllers, and summaries."""

import numpy as np
import pytest

from reliable_sem.core import Replay
from reliable_sem.policy import (
    run_full_sequential,
    run_low_dwell_sequential,
    summarize_decisions,
)
from reliable_sem.uncertainty import FoldModelBundle


def _make_synthetic_fixture():
    rng = np.random.default_rng(123)
    regions = []
    images = {}
    labels = {}
    for spec in ("S1", "S2", "S3"):
        for k in range(2):
            roi = f"{spec}_R{k}"
            views_meta = {
                "bse_low": {"file_id": 1, "dwell_s": 3e-7},
                "se_low": {"file_id": 2, "dwell_s": 3e-7},
                "bse_high": {"file_id": 3, "dwell_s": 1e-5},
                "se_high": {"file_id": 4, "dwell_s": 1e-5},
            }
            regions.append(
                {
                    "roi": roi,
                    "specimen": spec,
                    "crop_yxhw": [0, 0, 64, 64],
                    "views": views_meta,
                }
            )
            lbl = np.zeros((64, 64), dtype=bool)
            lbl[16:48, 16:48] = True
            labels[roi] = lbl
            for v in views_meta:
                base = rng.normal(185, 8 if "high" in v else 15, size=(64, 64))
                base[lbl] -= 65.0
                images[(roi, v)] = np.clip(base, 0, 255).astype(np.uint8)
    return regions, lambda r, v: images[(r, v)], lambda r: labels[r]


def test_fold_model_bundle_rejects_leakage_and_fits_submodels():
    regions, img_fn, lbl_fn = _make_synthetic_fixture()
    train_only = [r for r in regions if r["specimen"] != "S3"]
    with pytest.raises(ValueError, match="leaked"):
        FoldModelBundle(backbone="logreg", downsample=2, n_samples_per_roi=300, min_area=10, hole_area=10).fit(
            "S1", train_only, img_fn, lbl_fn
        )

    bundle = FoldModelBundle(
        backbone="ensemble",
        downsample=2,
        n_samples_per_roi=400,
        tune_threshold=False,
        min_area=10,
        hole_area=10,
        seed=42,
    ).fit("S3", train_only, img_fn, lbl_fn)
    assert "S3" not in bundle.training_specimens
    assert len(bundle.sub_models["bse_low"]) == 2
    assert len(bundle.sub_models["low_fused"]) == 2
    feats_bse, _, _ = __import__("reliable_sem.features", fromlist=["extract_view_features"]).extract_view_features(
        img_fn(train_only[0]["roi"], "bse_low"), downsample=2
    )
    s1 = bundle.assess_stage1({"bse_low": feats_bse}, (64, 64))
    assert s1.calib_band_pp >= 0.0
    assert s1.model_disagree_pp >= 0.0
    assert s1.risk_pp >= 0.0


def test_sequential_controllers_respect_replay_and_branch_paths():
    regions, img_fn, lbl_fn = _make_synthetic_fixture()
    train_only = [r for r in regions if r["specimen"] != "S3"]
    test_reg = [r for r in regions if r["specimen"] == "S3"][0]
    bundle = FoldModelBundle(
        backbone="logreg",
        downsample=2,
        n_samples_per_roi=400,
        tune_threshold=False,
        min_area=10,
        hole_area=10,
        seed=42,
    ).fit("S3", train_only, img_fn, lbl_fn)

    # 1. Generous Stage-1 threshold -> early stop on bse_low only
    rep_early = Replay(test_reg, img_fn)
    d_early = run_low_dwell_sequential(
        test_reg, rep_early, bundle, tau_stop1_pp=999.0, tau_abstain_pp=999.0
    )
    assert d_early.final_views == ("bse_low",)
    assert d_early.decision_path == "bse_low->accept"
    assert d_early.accepted is True
    assert np.isclose(d_early.cost_proxy, rep_early.cost)

    # 2. Strict Stage-1 & tight abstention -> upgrades to se_low then abstains
    rep_abs = Replay(test_reg, img_fn)
    d_abs = run_low_dwell_sequential(
        test_reg, rep_abs, bundle, tau_stop1_pp=-1.0, tau_abstain_pp=-1.0
    )
    assert d_abs.final_views == ("bse_low", "se_low")
    assert d_abs.decision_path == "bse_low->se_low->abstain"
    assert d_abs.accepted is False
    assert np.isclose(d_abs.cost_proxy, rep_abs.cost)
    assert d_abs.cost_proxy > d_early.cost_proxy

    # 3. Full sequential escalation all the way to bse_high when tau_stop1, tau_stop2 < 0 and conflict_guard=None
    rep_full = Replay(test_reg, img_fn)
    d_full = run_full_sequential(
        test_reg,
        rep_full,
        bundle,
        tau_stop1_pp=-1.0,
        tau_stop2_pp=-1.0,
        tau_abstain_pp=999.0,
        conflict_guard_pp=None,
    )
    assert d_full.final_views == ("bse_low", "se_low", "bse_high")
    assert d_full.decision_path == "bse_low->se_low->bse_high->accept"
    assert d_full.accepted is True
    assert np.isclose(d_full.cost_proxy, rep_full.cost)


def test_summarize_decisions_handles_empty_fold_and_both_denominators():
    rows = [
        {"policy": "p", "specimen": "A", "roi": "A1", "accepted": True, "error_pp": 2.0, "iou": 0.8, "cost_proxy": 10.0},
        {"policy": "p", "specimen": "A", "roi": "A2", "accepted": True, "error_pp": 8.0, "iou": 0.4, "cost_proxy": 10.0},
        {"policy": "p", "specimen": "B", "roi": "B1", "accepted": False, "error_pp": 20.0, "iou": 0.2, "cost_proxy": 20.0},
        {"policy": "p", "specimen": "B", "roi": "B2", "accepted": False, "error_pp": 30.0, "iou": 0.1, "cost_proxy": 20.0},
    ]
    res = summarize_decisions(rows, tolerance_pp=5.0)["p"]
    assert np.isclose(res["coverage"], 0.5)
    assert np.isclose(res["mae_pp"], 5.0)
    assert np.isclose(res["wrong_stop_fraction_of_all"], 0.25)  # (0.5 + 0.0)/2
    assert np.isclose(res["wrong_stop_fraction_of_accepted"], 0.5)  # fold B skipped since 0 accepted
    assert np.isclose(res["cost_proxy"], 15.0)
