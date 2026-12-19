"""Tests for the stop_policy extension.

The decision-rule tests need only numpy; the model tests are skipped when
torch is not installed.
"""

import numpy as np
import pytest

from stop_policy import config as C
from stop_policy.data import normalise
from stop_policy.evaluate import inner_summary, paired_table
from stop_policy.policy import combine, decide, iou, make_row, pick_examples, policy_name, random_name, random_upgrade_sets


# ---------------- decision rule ----------------
def test_combine_average_and_disagreement():
    answer, dis = combine(0.30, 0.40)
    assert answer == pytest.approx(0.35)
    assert dis == pytest.approx(10.0)


def test_decide_threshold_inclusive_and_accept_all():
    assert decide(5.0, 5)
    assert not decide(5.01, 5)
    assert decide(99.0, None)


def test_policy_names():
    assert policy_name(None) == "ours_accept_all"
    assert policy_name(5) == "ours_T5"


def test_make_row_matches_summarize_format():
    r = {"specimen": "S", "roi": "S_R"}
    row = make_row("p", r, 0.30, 0.25, True, 10.0, ["bse_low", "se_low"])
    assert row["error_pp"] == pytest.approx(5.0)
    assert row["requested"] == "bse_low;se_low"
    assert set(row) >= {"policy", "specimen", "prediction_fraction", "reference_fraction",
                        "error_pp", "accepted", "cost_proxy"}


def test_random_upgrade_sets_reproducible_and_half():
    a, b = random_upgrade_sets(4), random_upgrade_sets(4)
    assert a == b and len(a) == C.N_SEEDS
    assert all(len(s) == 2 for s in a)


def test_policy_never_requests_high_dwell():
    assert C.FIRST_VIEW.endswith("_low") and C.SECOND_VIEW.endswith("_low")


def test_headline_threshold_equals_tolerance():
    assert C.T_HEADLINE == C.TOL and C.T_HEADLINE in C.T_LIST


def test_random_upgrade_budgets():
    for frac, k in [(0.25, 1), (0.5, 2), (0.75, 3), (1.0, 4)]:
        assert all(len(s) == k for s in random_upgrade_sets(4, 3, frac))
    assert random_name(0.25, 7) == "random_upgrade_b25_s7"


def test_iou():
    a = np.array([[1, 1], [0, 0]], bool)
    b = np.array([[1, 0], [0, 0]], bool)
    assert iou(a, b) == pytest.approx(0.5)
    assert iou(np.zeros((2, 2), bool), np.zeros((2, 2), bool)) == 1.0


def _trace(roi, err_low, err_avg, decision):
    return dict(roi=roi, err_bse_low_pp=err_low, error_pp=err_avg, decision=decision)


def test_pick_examples():
    ex = pick_examples([_trace("helped", 9, 2, "ACCEPT"), _trace("caught", 8, 7, "ABSTAIN"),
                        _trace("wrong", 6, 6, "ACCEPT"), _trace("needless", 1, 1, "ABSTAIN")])
    assert [t["roi"] for t in ex["se_low_helped"]] == ["helped"]
    assert [t["roi"] for t in ex["caught_error"]] == ["caught"]
    assert [t["roi"] for t in ex["confident_wrong"]] == ["wrong"]
    assert [t["roi"] for t in ex["needless_abstain"]] == ["needless"]


# ---------------- data ----------------
def test_normalise_range_and_dtype():
    img = np.random.default_rng(0).normal(100, 20, (64, 64))
    out = normalise(img)
    assert out.dtype == np.float32
    assert out.min() >= 0 and out.max() <= 1


def test_normalise_constant_image_does_not_divide_by_zero():
    out = normalise(np.full((8, 8), 7.0))
    assert np.isfinite(out).all()


# ---------------- inner analysis ----------------
def _rec(trained_on, roi, view, true, pred):
    return dict(kind="inner", held_out="", trained_on=trained_on, specimen="B", roi=roi, view=view,
                modality="BSE" if view.startswith("bse") else "SE", true=true, pred=pred,
                err=abs(pred - true), spread=1.0, amb=1.0)


def test_paired_table_and_inner_summary():
    rows = []
    for roi, preds in [("B_1", (30, 32, 31, 33)), ("B_2", (20, 40, 25, 35))]:
        for v, p in zip(["bse_low", "se_low", "bse_high", "se_high"], preds):
            rows.append(_rec("A", roi, v, 30.0, float(p)))
    paired = {p["roi"]: p for p in paired_table(rows)}
    assert paired["B_1"]["disagree"] == pytest.approx(2.0)
    assert paired["B_2"]["avg"] == pytest.approx(30.0)
    s = inner_summary(rows, thresholds=(5, None))
    assert s["n"] == 2
    assert s["curve"][0]["coverage"] == pytest.approx(0.5)
    assert s["curve"][1]["coverage"] == pytest.approx(1.0)


# ---------------- model (needs torch) ----------------
def test_unet_output_shape_and_loss():
    torch = pytest.importorskip("torch")
    from stop_policy.model import UNetGN, loss_fn

    m = UNetGN().eval()
    x = torch.rand(2, 1, 64, 64)
    with torch.no_grad():
        y = m(x)
    assert y.shape == x.shape
    target = (torch.rand_like(x) > 0.5).float()
    assert float(loss_fn(y, target)) > 0


def test_model_file_names_match_saved_models(tmp_path):
    pytest.importorskip("torch")
    from stop_policy.model import model_path

    assert model_path(tmp_path, "BSE", "AsCast", 0).name == "unetgn_test_AsCast_seed0.pt"
    assert model_path(tmp_path, "SE", "AsCast", 4).name == "unetgn_SE_test_AsCast_seed4.pt"
