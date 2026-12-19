"""Tests for the computations the results rest on. Run from the repo root: python -m pytest tests"""

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

from src.data.loading import PATCH, TRACES, agent_image, load_trace
from src.features.patch import describe, wall_mask
from src.features.sets import LINEAR, POOL, SQUARED
from src.models.choice import (
    cross_validate, evidence_count, fit_weights, formula, permutation_p, pick_metrics, select_penalty)
from src.models.standardize import Standardizer


def test_pick_metrics_handles_ties():
    scores = np.array([[3.0, 3.0, 1.0], [1.0, 2.0, 3.0], [5.0, 4.0, 4.0]])
    m = pick_metrics(scores, np.array([0, 1, 2]))
    np.testing.assert_allclose(m["top1"], [0.5, 0.0, 0.0])
    np.testing.assert_allclose(m["rank"], [1.5, 2.0, 2.5])
    np.testing.assert_allclose(m["top3"], [1.0, 1.0, 1.0])


def test_fit_weights_recovers_known_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 20, 3))
    true = np.array([1.5, -1.0, 0.0])
    chosen = np.array([rng.choice(20, p=p) for p in softmax(X @ true, axis=1)])
    np.testing.assert_allclose(fit_weights(X, chosen, penalty=0.1), true, atol=0.15)


def test_cross_validation_never_trains_on_test_steps():
    seen = []

    def fit_predict(train, test):
        assert not set(train) & set(test)
        seen.extend(test)
        return np.zeros((len(test), 20))

    cross_validate(fit_predict, 100, folds=5, repeats=2)
    assert sorted(seen) == sorted(list(range(100)) * 2)


def test_random_agent_scores_chance_and_permutation_p_is_calibrated():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 20, 4))
    chosen = rng.integers(0, 20, 100)
    oof = cross_validate(formula(X, chosen, 1.0), 100, repeats=1)
    assert pick_metrics(oof[0], chosen)["top1"].mean() < 0.15
    null = rng.normal(size=(200, 4))
    assert permutation_p(np.zeros(4), null).min() > 0.9  # a zero weight is never significant


def test_evidence_count_flags_sparse_features():
    X = np.zeros((10, 20, 2))
    X[:, :, 1] = np.arange(20)  # dense feature
    X[0, 3, 0] = 1.0            # sparse feature: one non-zero candidate, picked once
    counts = evidence_count(X, np.array([3] + [0] * 9))
    assert counts[0] == 1 and counts[1] == 10


def test_select_penalty_returns_grid_value():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 20, 3))
    assert select_penalty(X, rng.integers(0, 20, 60)) in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def test_patches_are_exact_crops_of_the_agent_image():
    image = agent_image()
    decision = load_trace(TRACES[0])[0]
    patch = np.asarray(decision["selected_patch"], dtype=np.float32)
    x, y = decision["position"]
    r, c = y - PATCH // 2, x - PATCH // 2
    np.testing.assert_array_equal(image[r : r + PATCH, c : c + PATCH], patch)


def test_wall_detector_finds_a_drawn_line_and_ignores_flat_noise():
    rng = np.random.default_rng(3)
    flat = 0.5 + 0.01 * rng.normal(size=(20, 20))
    line = flat.copy()
    line[:, 9] = 0.05
    assert not wall_mask(flat).any()
    assert wall_mask(line)[:, 8:11].sum() >= 15
    assert describe(line)["wall_segments"] == 1


def test_standardizer_preferred_value_matches_numerical_peak():
    rng = np.random.default_rng(4)
    table = pd.DataFrame(rng.normal(size=(500, len(LINEAR))), columns=LINEAR)
    std = Standardizer(table)
    a, b, f = 0.8, -0.5, SQUARED[0]
    grid = pd.DataFrame(np.repeat(table.mean().to_numpy()[None], 401, axis=0), columns=LINEAR)
    grid[f] = np.linspace(table[f].min(), table[f].max(), 401)
    Z = std.transform(grid)
    score = a * Z[f] + b * Z[f"{f}^2"]
    assert grid[f][score.argmax()] == pytest.approx(std.preferred_value(f, a, b), abs=0.02)
    assert list(Z.columns) == POOL


def test_saved_reward_model_scores_raw_patches_like_the_training_pipeline():
    from src.data.feature_table import design, load_table
    from src.models.reward_model import MODELS, RewardModel

    model = RewardModel.load(MODELS / "gpt_decision_trace_0__full.json")
    table = load_table()
    m = (table["trace"] == "gpt_decision_trace_0").to_numpy()
    X = design(model.standardize(table[m]), model.terms)
    patches = np.asarray(load_trace("gpt_decision_trace_0")[7]["patches"])
    np.testing.assert_allclose(model.scores(patches), X[7] @ np.asarray(model.weights), atol=1e-6)
