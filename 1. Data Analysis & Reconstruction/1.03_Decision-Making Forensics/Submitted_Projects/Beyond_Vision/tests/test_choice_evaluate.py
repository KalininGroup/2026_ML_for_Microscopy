import numpy as np
import pytest
from scipy.optimize import check_grad

import json

from dmf import choice, dataset, evaluate, features, transfer


@pytest.fixture(scope="module")
def dev_x():
    cs = dataset.load_candidate_sets()["A"]
    f = features.content_features(cs.patches[dataset.DEV_STEPS])
    x = features.feature_matrix(f, features.CONTENT_FEATURES)
    return choice.Standardiser.fit(x).transform(x)


def _simulate(x, coef, rng):
    logp = choice.log_probs(x, coef)
    gumbel = rng.gumbel(size=logp.shape)
    return (logp + gumbel).argmax(-1)


def test_gradient_matches_finite_differences(dev_x):
    rng = np.random.default_rng(0)
    x = dev_x[:15, :, :4]
    y = rng.integers(0, 20, (2, 15))
    coef = rng.normal(size=(2, 4))
    f = lambda v: choice._nll_and_grad(v.reshape(2, 4), x, y)[0]
    g = lambda v: choice._nll_and_grad(v.reshape(2, 4), x, y)[1].ravel()
    assert check_grad(f, g, coef.ravel()) < 1e-4


def test_modes_agree_for_a_single_agent(dev_x):
    y = np.random.default_rng(1).integers(0, 20, (1, 70))
    base = choice.fit(dev_x, y, "independent", lam=1.0)
    assert np.allclose(base, choice.fit(dev_x, y, "shared", lam=1.0), atol=1e-3)
    assert np.allclose(base, choice.fit(dev_x, y, "scaled", lam=1.0), atol=1e-3)


def test_planted_objective_is_recovered(dev_x):
    rng = np.random.default_rng(2)
    true = np.zeros((1, dev_x.shape[-1]))
    true[0, [0, 8, 9]] = [1.5, 3.0, -2.0]
    y = _simulate(dev_x, true, rng)
    est = choice.fit(dev_x, y, "independent", lam=1.0)
    assert np.corrcoef(true.ravel(), est.ravel())[0, 1] > 0.8
    assert np.all(np.sign(est[0, [0, 8, 9]]) == np.sign(true[0, [0, 8, 9]]))


def test_pooling_models_behave_on_opposite_agents(dev_x):
    rng = np.random.default_rng(3)
    w = np.zeros(dev_x.shape[-1]); w[1] = 3.0
    y = np.stack([_simulate(dev_x, w[None], rng)[0], _simulate(dev_x, -w[None], rng)[0]])
    shared = choice.fit(dev_x, y, "shared", lam=1.0)
    indep = choice.fit(dev_x, y, "independent", lam=1.0)
    partial = choice.fit(dev_x, y, "partial", lam=1.0, lam_dev=1.0)
    ll = lambda c: evaluate.decision_scores(choice.log_probs(dev_x, c), y)["logp"].mean()
    assert ll(indep) > ll(shared) + 0.3
    assert ll(partial) > ll(shared) + 0.3
    assert indep[0, 1] > 0 > indep[1, 1]


def test_grouped_folds_never_split_a_step():
    groups = np.array([0, 0, 1, 2, 2, 2, 3, 4, 5, 5])
    seen = []
    for train, test in evaluate.grouped_folds(groups, 3, np.random.default_rng(0)):
        assert set(groups[train]) & set(groups[test]) == set()
        seen.extend(test)
    assert sorted(seen) == list(range(len(groups)))


def test_nested_cv_on_random_labels_is_near_chance(dev_x):
    y = np.random.default_rng(4).integers(0, 20, (1, 70))
    res = evaluate.nested_cv(dev_x, y, "independent", {"lam": [1.0, 100.0]}, repeats=2, seed=0)
    scores = evaluate.summarise(evaluate.decision_scores(res["logp"], np.broadcast_to(y, (2, 1, 70))))
    assert scores["top1"] < 0.15
    assert scores["logp"] < evaluate.UNIFORM_LOGP + 0.05


def test_decision_scores_identify_a_perfect_model():
    logp = np.log(np.full((1, 3, 20), 0.01))
    y = np.array([[4, 0, 19]])
    for t, j in enumerate(y[0]):
        logp[0, t, j] = np.log(0.81)
    s = evaluate.summarise(evaluate.decision_scores(logp, y))
    assert s["top1"] == 1.0 and s["rank"] == 1.0


def test_rolling_origin_trains_only_on_the_past(dev_x):
    """Labels of a test block and of every later step must not affect its forecast."""
    rng = np.random.default_rng(5)
    y = rng.integers(0, 20, (1, 70))
    a = evaluate.rolling_origin(dev_x, y, "independent", {"lam": [1.0]}, first_test=40, block=10)
    y2 = y.copy()
    y2[0, 50:] = (y2[0, 50:] + 7) % 20          # change labels of block [50, 60) and later
    b = evaluate.rolling_origin(dev_x, y2, "independent", {"lam": [1.0]}, first_test=40, block=10)
    assert list(a["steps"]) == list(range(40, 70))
    assert np.allclose(a["logp"][:, :20], b["logp"][:, :20])   # blocks [40,50) and [50,60) unchanged
    assert not np.allclose(a["logp"][:, 20:], b["logp"][:, 20:])


# ----------------------------------------------- representation as a hyper-parameter (D-026)
def _two_representations(dev_x):
    rng = np.random.default_rng(11)
    good = dev_x[:40, :, :3]
    noise = rng.normal(size=good.shape)
    y = _simulate(good, np.array([[3.0, -2.0, 1.5]]), rng)
    return {"noise": noise, "good": good}, y


def test_single_representation_dict_equals_plain_array(dev_x):
    designs, y = _two_representations(dev_x)
    grid = {"lam": [0.1, 10.0]}
    a = evaluate.nested_cv(designs["good"], y, "independent", grid, 4, 3, 1, seed=5)
    b = evaluate.nested_cv({"good": designs["good"]}, y, "independent", grid, 4, 3, 1, seed=5)
    assert np.array_equal(a["logp"], b["logp"])
    assert [h["lam"] for h in a["hyper"]] == [h["lam"] for h in b["hyper"]]


def test_inner_cv_selects_the_informative_representation(dev_x):
    designs, y = _two_representations(dev_x)
    res = evaluate.nested_cv(designs, y, "independent", {"lam": [0.1, 10.0]}, 4, 3, 1, seed=5)
    assert all(h["rep"] == "good" for h in res["hyper"])     # although "noise" comes first in the grid
    fixed = evaluate.nested_cv(designs["good"], y, "independent", {"lam": [0.1, 10.0]}, 4, 3, 1, seed=5)
    assert np.allclose(res["logp"], fixed["logp"])
    _, _, hyper = evaluate.fit_full(designs, y, "independent", {"lam": [0.1, 10.0]}, 3, seed=5)
    assert hyper["rep"] == "good"


def test_test_fold_labels_cannot_influence_selection(dev_x):
    """Changing the labels of an outer test fold must leave that fold's selection unchanged."""
    designs, y = _two_representations(dev_x)
    y = y.copy()
    grid, seed = {"lam": [0.1, 1.0, 10.0]}, 5
    base = evaluate.nested_cv(designs, y, "independent", grid, 4, 3, 1, seed=seed)
    folds = evaluate.grouped_folds(np.arange(40), 4, np.random.default_rng([seed, 0]))
    _, test = folds[0]
    y_changed = y.copy()
    y_changed[0, test] = (y[0, test] + 7) % 20
    changed = evaluate.nested_cv(designs, y_changed, "independent", grid, 4, 3, 1, seed=seed)
    assert changed["hyper"][0] == base["hyper"][0]
    assert np.array_equal(changed["logp"][0][:, test], base["logp"][0][:, test])


# ------------------------------------------------------------------------ stored models
def test_stored_model_reproduces_the_fitted_model_after_json_round_trip(dev_x):
    rng = np.random.default_rng(3)
    names = ["a", "b", "c"]
    raw = dev_x[:30, :, :3] * 2.0 + 1.0                    # unstandardised on purpose
    disp = dev_x[:30, :, 3:6] * 0.5 - 2.0
    designs = transfer.stack_representations(raw, disp)
    y = _simulate(dev_x[:30, :, :3], np.array([[2.0, -1.0, 0.5]]), rng)
    models = {}
    for rep in transfer.REPRESENTATIONS:
        coef, scaler, hyper = evaluate.fit_full(designs[rep], y, "independent", {"lam": [1.0]}, 3, seed=1)
        models[f"agent/{rep}"] = transfer.record(coef[0], scaler, "independent", rep, hyper["lam"], names)
        expected = choice.log_probs(scaler.transform(designs[rep]), coef)[0]
        stored = transfer.log_probs(json.loads(json.dumps(models)), designs)[f"agent/{rep}"]
        assert np.allclose(stored, expected)
    models["agent/selected"] = {"pointer": "agent/both"}
    out = transfer.log_probs(models, designs)
    assert np.array_equal(out["agent/selected"], out["agent/both"])
    assert np.allclose(np.exp(out["agent/raw"]).sum(-1), 1.0)
    assert models["agent/both"]["columns"] == ["raw:a", "raw:b", "raw:c", "display:a", "display:b", "display:c"]


def test_fit_records_optimiser_status_and_warns_when_not_converged(dev_x):
    y = np.random.default_rng(8).integers(0, 20, (2, 70))
    choice.fit_report(reset=True)
    for mode in choice.MODES:
        choice.fit(dev_x, y, mode)
    report = choice.fit_report()
    assert set(report) == set(choice.MODES)
    assert all(r["fits"] == 1 and r["not_converged"] == 0 and r["max_abs_gradient"] < 0.05 for r in report.values())
    with pytest.warns(choice.ConvergenceWarning):
        choice.fit(dev_x, y, "independent", options={"maxiter": 1})
    assert choice.fit_report(reset=True)["independent"]["not_converged"] == 1
    assert choice.fit_report() == {}


def test_partial_pooling_common_vector_is_a_shrunken_sum(dev_x):
    """First-order conditions give c = lam_dev * sum_a B[a] / (lam + A * lam_dev) (review round 2, R2-02):
    the common vector is determined by the penalties, not identified separately by the likelihood."""
    y = np.random.default_rng(9).integers(0, 20, (2, 70))
    lam, lam_dev = 1.0, 10.0
    total = choice.fit(dev_x, y, "partial", lam=lam, lam_dev=lam_dev, options={"ftol": 1e-15, "gtol": 1e-10})
    common = lam_dev * total.sum(0) / (lam + 2 * lam_dev)
    _, grad = choice._nll_and_grad(total, dev_x, y)
    assert np.abs(grad + lam_dev * (total - common)).max() < 1e-4      # stationarity in each deviation
    assert np.abs(grad.sum(0) + lam * common).max() < 1e-4              # stationarity in the common vector


def test_transfer_tables_report_rank_contrasts_for_every_fixed_representation():
    import run_gpt2_transfer as rt

    rng = np.random.default_rng(10)
    y = rng.integers(0, 20, 70)                                         # mock choices
    keys = [f"{t}/{r}" for t in ("gpt0", "gpt1") for r in ("raw", "display", "both")]
    logp = {k: np.log(rng.dirichlet(np.ones(20), 70)) for k in keys}
    logp["gpt0/selected"], logp["gpt1/selected"] = logp["gpt0/both"], logp["gpt1/both"]
    roles = {"transfer_primary": {"gpt0": "gpt0/selected", "gpt1": "gpt1/selected"},
             "transfer_sensitivity": {r: {t: f"{t}/{r}" for t in ("gpt0", "gpt1")} for r in ("raw", "display", "both")}}
    out = rt.tables(logp, y, roles, 500, 0)
    for rep in ("raw", "display", "both"):
        assert set(out["sensitivity_fixed_representation"][rep]) == {"rank", "logp"}
    fam = out["primary"]["family"]
    assert set(fam) == {"alignment_gpt0", "alignment_gpt1", "contrast_gpt0_minus_gpt1"}
    for row in fam.values():                                            # the family interval contains the nominal one
        assert row["family"]["ci"][0] <= row["nominal"]["ci"][0] and row["family"]["ci"][1] >= row["nominal"]["ci"][1]
    assert fam["contrast_gpt0_minus_gpt1"]["nominal"]["mean"] == pytest.approx(
        out["sensitivity_fixed_representation"]["both"]["rank"]["mean"])


def test_transfer_readings_follow_the_fixed_rules():
    import run_gpt2_transfer as rt

    assert rt.comparison("positive", "inconclusive", "positive") == "closer_gpt0"
    assert rt.comparison("negative", "positive", "negative") == "closer_gpt1"
    assert rt.comparison("positive", "positive", "inconclusive") == "both"
    assert rt.comparison("positive", "inconclusive", "inconclusive") == "one_only"
    assert rt.comparison("inconclusive", "inconclusive", "positive") == "neither"   # a contrast alone claims nothing
    assert rt.comparison("negative", "negative", "inconclusive") == "neither"
    assert "third objective" in rt.COMPARISON["neither"]


def test_ranks_average_ties_in_scoring_and_in_the_power_simulation():
    logp = np.log(np.array([[0.4, 0.2, 0.2, 0.2]]))                     # three candidates tied
    rank = evaluate.decision_scores(logp, np.array([1]))["rank"]
    assert rank[0] == pytest.approx(1 / 3)                              # mean of ranks 0, 1/3, 2/3
    from scipy.stats import rankdata
    assert ((rankdata(logp, axis=-1) - 1) / 3)[0, 1] == pytest.approx(rank[0])     # the power simulation's formula
