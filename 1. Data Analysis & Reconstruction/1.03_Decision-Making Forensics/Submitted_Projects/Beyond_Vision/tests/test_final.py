"""Final-evaluation machinery on synthetic predictions and MOCK labels. No LOCKED label is involved."""
import numpy as np
import pytest

from dmf import choice, evaluate, final, transfer

NAMES = ["mean", "std", "mad"]


def record_for(models, comparators, analysis):
    return {"feature_names": NAMES, "models": models, "comparators": comparators, "analysis": analysis}


def test_subset_model_uses_columns_by_name_and_matches_a_manual_calculation():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(6, 20, 3))
    design = transfer.stack_representations(raw, rng.normal(size=(6, 20, 3)))
    scaler = choice.Standardiser.fit(raw[..., [0, 2]])
    m = final.subset_model([0.7, -1.2], scaler, "raw", 1.0, ["mean", "mad"])
    assert m["columns"] == ["raw:mean", "raw:mad"]
    u = scaler.transform(raw[..., [0, 2]]) @ np.array([0.7, -1.2])
    expected = u - np.log(np.exp(u).sum(-1, keepdims=True))
    assert np.allclose(final.predict(m, design, NAMES), expected)
    full = transfer.record(np.array([0.1, 0.2, 0.3]), choice.Standardiser.fit(raw), "independent", "raw", 1.0, NAMES)
    assert np.allclose(final.predict(full, design, NAMES), transfer.log_probs({"k": full}, design)["k"])


def test_rule_model_orders_candidates_by_the_raw_feature():
    raw = np.random.default_rng(1).normal(size=(5, 20, 3))
    design = transfer.stack_representations(raw, raw * 0)
    assert np.array_equal(final.predict(final.rule_model("std", "max"), design, NAMES).argmax(-1), raw[..., 1].argmax(-1))
    assert np.array_equal(final.predict(final.rule_model("std", "min"), design, NAMES).argmax(-1), raw[..., 1].argmin(-1))


def test_malformed_comparators_are_rejected():
    good = {"kind": "logit", "representation": "raw", "lam": 1.0, "columns": ["raw:mean"], "mean": [0.0], "scale": [1.0], "coef": [1.0]}
    final.check_comparators(record_for({}, {"c": good}, {}))
    for bad in ({**good, "columns": ["raw:nope"]}, {**good, "scale": [0.0]}, {**good, "coef": [float("nan")]},
                {**good, "columns": ["raw:mad", "raw:mean"], "mean": [0, 0], "scale": [1, 1], "coef": [1, 1]},
                {"kind": "rule", "representation": "raw", "feature": "nope", "direction": "max"}):
        with pytest.raises(ValueError):
            final.check_comparators(record_for({}, {"c": bad}, {}))
    with pytest.raises(ValueError):
        final.check_comparators(record_for({"c": good}, {"c": good}, {}))


def test_binomial_threshold_for_three_primary_endpoints():
    assert final.binomial_p(5, 30) < 0.05 / 3 < final.binomial_p(4, 30)
    assert final.binomial_p(0, 30) == pytest.approx(1.0)


def test_tables_compute_endpoints_contrasts_and_readings_from_mock_labels():
    rng = np.random.default_rng(2)
    raw = rng.normal(size=(30, 20, 3))
    design = transfer.stack_representations(raw, raw)
    scaler = choice.Standardiser.fit(raw)
    good = transfer.record(np.array([3.0, 0.0, 0.0]), scaler, "independent", "raw", 1.0, NAMES)
    flat = transfer.record(np.array([0.0, 0.0, 0.0]), scaler, "independent", "raw", 1.0, NAMES)
    models = {"gpt0/raw": good, "gpt0/selected": {"pointer": "gpt0/raw"}, "gpt0/flat": flat}
    comparators = {"rule/gpt0": final.rule_model("mean", "max")}
    analysis = {
        "rows": {"gpt0": ["gpt0/selected", "gpt0/flat", "rule/gpt0"]},
        "primary_endpoints": {"gpt0": "gpt0/selected"}, "families": ["secondary"],
        "contrasts": [
            {"id": "good_minus_flat", "metric": "logp", "status": "confirmatory", "family": "secondary", "expected_sign": 1,
             "terms": [["gpt0", "gpt0/raw", "gpt0/flat"]]},
            {"id": "wrong_direction", "metric": "logp", "status": "confirmatory", "family": "secondary", "expected_sign": -1,
             "terms": [["gpt0", "gpt0/raw", "gpt0/flat"]]},
            {"id": "rank_vs_half", "metric": "rank", "status": "descriptive", "terms": [["gpt0", "gpt0/raw", final.UNIFORM]]}]}
    record = record_for(models, comparators, analysis)
    predictors = final.all_predictors(record)
    pred = {"A": {k: final.predict(m, design, NAMES) for k, m in predictors.items()}}
    y = (pred["A"]["gpt0/raw"] + rng.gumbel(size=(30, 20))).argmax(-1)          # mock choices that follow the good model
    out = final.tables(record, pred, {"gpt0": y}, 2000, 0)

    row = out["rows"]["gpt0"]["gpt0/selected"]
    assert row["top1_hits"] == int((pred["A"]["gpt0/raw"].argmax(-1) == y).sum()) and row["n"] == 30
    assert out["rows"]["gpt0"]["gpt0/flat"]["logp_minus_uniform"]["mean"] == pytest.approx(0.0)
    assert "logp_minus_uniform" not in out["rows"]["gpt0"]["rule/gpt0"]         # a rule has no probabilities
    assert out["rows"]["gpt0"]["rule/gpt0"]["top1_hits"] == row["top1_hits"]     # same ordering as the one-feature model
    assert out["primary_endpoints"]["gpt0"]["reading"].startswith("predicted above chance")
    assert out["primary_endpoints"]["gpt0"]["family_alpha"] == pytest.approx(0.05)

    c = out["contrasts"]
    expected = (evaluate.decision_scores(pred["A"]["gpt0/raw"], y)["logp"] - evaluate.UNIFORM_LOGP).mean()
    assert c["good_minus_flat"]["nominal"]["mean"] == pytest.approx(expected)
    assert c["good_minus_flat"]["family"]["level"] == pytest.approx(1 - 0.05 / 2)   # two confirmatory contrasts in the family
    assert c["good_minus_flat"]["reading"] == "confirmed on held-out decisions"
    assert c["wrong_direction"]["reading"] == "reversed on held-out decisions"
    assert "reading" not in c["rank_vs_half"] and c["rank_vs_half"]["nominal"]["mean"] > 0


def test_inconclusive_readings_keep_the_sign_information():
    assert final._reading(-0.1, 0.3, 0.1, 1) == "direction consistent with DEV, not confirmed"
    assert final._reading(-0.3, 0.1, -0.1, 1) == "not consistent with DEV, inconclusive"
    assert final._reading(-0.3, -0.1, -0.2, -1) == "confirmed on held-out decisions"


def test_step_scores_agree_with_the_dev_scorer_and_break_ties_towards_the_lower_index():
    rng = np.random.default_rng(3)
    logp, y = rng.normal(size=(40, 20)), rng.integers(0, 20, 40)
    new, old = final.step_scores(logp, y), evaluate.decision_scores(logp, y)
    assert all(np.array_equal(new[k], old[k]) for k in old)
    tied = np.zeros((2, 20))
    s = final.step_scores(tied, np.array([0, 3]))
    assert s["top1"].tolist() == [1.0, 0.0] and s["top3"].tolist() == [1.0, 0.0] and s["rank"].tolist() == [0.5, 0.5]
    assert s["order"][0].tolist() == list(range(20))


def test_exact_uniform_rank_test_matches_enumeration():
    pred = np.array([[0.1, 0.5, 0.3], [0.9, 0.2, 0.4]])                       # rank positions [0, 2, 1] and [2, 0, 1]
    sums = [a + b for a in range(3) for b in range(3)]                         # the nine equally likely outcomes
    for y in ([0, 1], [1, 0], [2, 2], [1, 1]):
        out = final.exact_uniform_rank_p(pred, np.array(y))
        total = [0, 2, 1][y[0]] + [2, 0, 1][y[1]]
        assert out["sum_of_rank_positions"] == total and out["expected_under_uniform"] == 2
        assert out["p_ranked_low"] == pytest.approx(sum(v <= total for v in sums) / 9)
        assert out["p_ranked_high"] == pytest.approx(sum(v >= total for v in sums) / 9)
        assert out["p_two_sided"] == pytest.approx(sum(abs(v - 2) >= abs(total - 2) for v in sums) / 9)
    assert final.exact_uniform_rank_p(np.zeros((2, 3)), np.array([0, 1])) is None      # ties: the test does not apply


def test_prediction_check_counts_ties_and_rejects_malformed_matrices():
    record = record_for({}, {"r": final.rule_model("mean", "max")},
                        {"rows": {"gpt0": ["r"], "gpt2": ["r"]}, "contrasts": []})
    good = np.random.default_rng(4).normal(size=(30, 20))
    tied = good.copy(); tied[5, 1] = tied[5, 0]
    assert final.check_predictions(record, {"A": {"r": good}, "B": {"r": tied}}, 30) == {"steps_with_an_exact_tie": 1}
    for bad in ({"A": {"r": good}}, {"A": {"r": good}, "B": {}}, {"A": {"r": good[:29]}, "B": {"r": good}},
                {"A": {"r": np.where(good > 2, np.inf, good)}, "B": {"r": good}}):
        with pytest.raises(ValueError):
            final.check_predictions(record, bad, 30)
