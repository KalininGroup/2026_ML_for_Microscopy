import numpy as np
import pytest

from reliable_sem.core import Dataset, Replay, iou
from reliable_sem.demo import make_demo
from reliable_sem.v1 import (
    FEATURE_SETS,
    CalibrationModel,
    NormalizedStore,
    PolicyParams,
    RegionEvidence,
    RidgeRiskModel,
    V1Config,
    auroc,
    decide_sequential,
    evaluate_decision,
    feature_vector,
    fit_base,
    fit_calibration,
    fit_v1,
    summarize_rows,
)


@pytest.fixture
def dataset(tmp_path):
    make_demo(tmp_path / "demo", side=32)
    return Dataset(tmp_path / "demo")


def _evidence(risk_low=1.0, stage2=1.0, agree=1.0, risk_high=1.0):
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True
    return RegionEvidence(
        roi="r",
        specimen="s",
        low_pred=0.2,
        se_pred=0.3,
        high_pred=0.4,
        risk_low=risk_low,
        risk_se=2.0,
        risk_high=risk_high,
        stage2_risk=stage2,
        disagreement_pp=agree,
        low_cost=1.0,
        se_cost=2.0,
        high_cost=10.0,
        low_mask=mask,
        se_mask=mask,
        high_mask=mask,
    )


def test_sequential_policy_paths_and_costs():
    accept_low = decide_sequential(_evidence(risk_low=1.0), PolicyParams())
    assert accept_low["reason"] == "accept_low"
    assert accept_low["requested"] == "bse_low" and accept_low["cost_proxy"] == 1.0

    accept_se = decide_sequential(
        _evidence(risk_low=9.0, stage2=2.0, agree=3.0), PolicyParams()
    )
    assert accept_se["reason"] == "accept_se_agreement"
    assert accept_se["requested"] == "bse_low;se_low" and accept_se["cost_proxy"] == 3.0

    accept_high = decide_sequential(
        _evidence(risk_low=9.0, stage2=2.0, agree=30.0, risk_high=1.0), PolicyParams()
    )
    assert accept_high["reason"] == "accept_high" and accept_high["accepted"]
    assert accept_high["requested"] == "bse_low;se_low;bse_high"
    assert accept_high["cost_proxy"] == 13.0

    abstain = decide_sequential(
        _evidence(risk_low=9.0, stage2=2.0, agree=30.0, risk_high=20.0), PolicyParams()
    )
    assert abstain["reason"] == "abstain_high" and not abstain["accepted"]

    no_se = decide_sequential(
        _evidence(risk_low=9.0, stage2=1.0, agree=0.0, risk_high=1.0),
        PolicyParams(use_se=False),
    )
    assert no_se["requested"] == "bse_low;bse_high" and no_se["cost_proxy"] == 11.0


def test_decision_does_not_need_labels():
    ev = _evidence(risk_low=9.0, stage2=9.0, agree=30.0, risk_high=1.0)
    decision = decide_sequential(ev, PolicyParams())
    # RegionEvidence contains no reference label; decision is a pure function of it.
    assert "reference_fraction" not in vars(ev)
    assert decision["accepted"]


def test_calibration_offset_and_linear_are_fitted_and_clipped():
    truths = {"a": 0.2, "b": 0.4, "c": 0.6, "d": 0.8}
    raw = {
        "x": {"a": 0.4, "b": 0.6, "c": 0.8, "d": 1.0},
        "y": {"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.5},
    }
    offset = fit_calibration(raw, truths, "offset")
    assert offset.parameters["x"] == pytest.approx((-0.2,))
    assert offset.apply("x", 0.7) == pytest.approx(0.5)
    assert 0.0 <= offset.apply("x", 0.05) <= 1.0
    linear = fit_calibration(raw, truths, "linear")
    assert linear.apply("x", 0.4) == pytest.approx(0.2, abs=1e-6)
    assert linear.apply("x", 1.0) == pytest.approx(0.8, abs=1e-6)
    shrink = fit_calibration(
        {"z": {"a": 0.0, "b": 0.4, "c": 0.8, "d": 1.0}}, truths, "shrink_linear"
    )
    assert 0.5 < shrink.parameters["z"][1] < 1.0


def test_ridge_risk_nonnegative_and_handles_single_sample():
    model = RidgeRiskModel(alpha=2.0).fit([[0.0, 1.0], [1.0, 3.0], [2.0, 2.0]], [1, 2, 3])
    assert model.predict_one([-100.0, -100.0]) >= 0.0
    assert model.predict([[0.0, 1.0]]).shape == (1,)


def test_auroc_and_summary_denominators():
    assert auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0
    assert auroc([0.1, 0.2], [False, False]) is None
    rows = [
        dict(policy="p", specimen="A", roi="1", error_pp=1, iou=0.5, accepted=True, cost_proxy=2),
        dict(policy="p", specimen="A", roi="2", error_pp=10, iou=0.5, accepted=False, cost_proxy=4),
        dict(policy="p", specimen="B", roi="3", error_pp=20, iou=0.5, accepted=True, cost_proxy=6),
        dict(policy="p", specimen="B", roi="4", error_pp=0, iou=0.5, accepted=False, cost_proxy=8),
    ]
    summary = summarize_rows(rows, tolerance_pp=5)["p"]
    assert summary["mae_all_pp"] == pytest.approx((5.5 + 10.0) / 2)
    assert summary["mae_accepted_pp"] == pytest.approx((1 + 20) / 2)
    assert summary["coverage"] == 0.5
    assert summary["wrong_stop_fraction_of_all"] == 0.25
    assert summary["wrong_stop_fraction_of_accepted"] == 0.5
    assert summary["total_cost_proxy"] == 20.0


def test_fit_v1_never_reads_validation_labels(dataset):
    held, train, test = next(dataset.folds())
    allowed = {r["roi"] for r in train}
    labels = dataset.label

    def guarded(roi):
        assert roi in allowed, roi
        return labels(roi)

    store = NormalizedStore(dataset)
    model = fit_v1(train, store, guarded, V1Config(method="otsu", calibration="offset"))
    assert held not in model.training_specimens
    evidence = model.evidence(test[0], store)
    assert np.isfinite(evidence.low_pred) and np.isfinite(evidence.high_pred)
    assert evidence.low_cost == pytest.approx(
        Replay(test[0], dataset.image).request("bse_low").accumulated_cost
    )


def test_v1_predictions_are_deterministic(dataset):
    _, train, test = next(dataset.folds())
    store = NormalizedStore(dataset)
    a = fit_v1(train, store, dataset.label, V1Config(method="fitted", calibration="offset"))
    b = fit_v1(train, store, dataset.label, V1Config(method="fitted", calibration="offset"))
    ea = a.evidence(test[0], store)
    eb = b.evidence(test[0], store)
    assert ea.low_pred == eb.low_pred and ea.risk_low == eb.risk_low
    assert np.array_equal(ea.low_mask, eb.low_mask)
    assert np.array_equal(a.base.predict_mask(store(test[0]["roi"], "bse_low"), "bse_low"), ea.low_mask)


def test_fitted_base_threshold_on_grid_and_replay_cost_matches(dataset):
    _, train, test = next(dataset.folds())
    store = NormalizedStore(dataset)
    base = fit_base(train, store, dataset.label, "fitted")
    for view in ("bse_low", "bse_high", "se_low", "se_high"):
        threshold, bright = base.parameters[view]
        assert 0.1 <= threshold <= 0.9 and isinstance(bright, bool)
    replay = Replay(test[0], dataset.image)
    for view in ("bse_low", "se_low", "bse_high"):
        replay.request(view)
    model = fit_v1(train, store, dataset.label, V1Config(method="otsu", calibration="none"))
    evidence = model.evidence(test[0], store)
    assert replay.cost == pytest.approx(
        evidence.low_cost + evidence.se_cost + evidence.high_cost
    )


@pytest.mark.parametrize("feature_set", list(FEATURE_SETS))
def test_feature_vectors_are_finite_and_calibrated_fraction_is_attached(dataset, feature_set):
    _, train, test = next(dataset.folds())
    store = NormalizedStore(dataset)
    base = fit_base(train, store, dataset.label, "otsu")
    image = store(test[0]["roi"], "bse_low")
    features = feature_vector(image, "bse_low", base, 0.37, feature_set)
    assert features.shape == (len(FEATURE_SETS[feature_set]),)
    assert np.all(np.isfinite(features))
    if feature_set == "sem":
        assert features[-1] == pytest.approx(0.37)
        assert 0.0 <= features[3] <= 1.0 + 1e-9


def test_evaluate_decision_reports_all_and_accepted_errors():
    ev = _evidence(risk_low=1.0)
    truth = np.zeros((4, 4), dtype=bool)
    truth[0, 0] = True
    decision = dict(
        prediction_fraction=0.2,
        mask_view="low",
        accepted=False,
        reason="abstain_high",
        requested="bse_low",
        cost_proxy=1.0,
        risk_at_stop_pp=10.0,
    )
    row = evaluate_decision("p", ev, decision, truth, tolerance_pp=5.0)
    assert row["error_pp"] == pytest.approx(100 * abs(0.2 - 0.0625))
    assert row["iou"] == pytest.approx(iou(ev.low_mask, truth))
    assert not row["accepted"]
