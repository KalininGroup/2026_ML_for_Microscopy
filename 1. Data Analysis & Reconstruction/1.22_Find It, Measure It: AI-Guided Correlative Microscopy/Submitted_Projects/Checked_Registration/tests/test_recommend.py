import numpy as np
import pytest

from corrscope import recommend

pytestmark = pytest.mark.smoke


def test_a_good_score_beats_random_and_a_perfect_one_has_full_recall():
    rng = np.random.default_rng(0)
    truth = rng.gamma(2.0, size=400)
    perfect = recommend.evaluate(truth, truth)
    noisy = recommend.evaluate(truth + rng.normal(scale=1.0, size=400), truth)
    rand = recommend.random_plans(truth, n_plans=200)
    assert perfect["recall_top_0.2_at_0.2"] == 1.0 and perfect["recall_top_0.2_at_0.1"] == 0.5
    assert rand["auc"]["p95"] < noisy["auc"] < perfect["auc"] < 1.0
    assert abs(rand["capture_at_0.2"]["mean"] - 0.2) < 0.01 and abs(rand["auc"]["mean"] - 0.5) < 0.01


def test_tile_statistics_and_missing_data():
    yy, xx = np.indices((40, 40)).astype(float)
    plane = 0.5 * xx + 2.0 * yy                      # a tilted but perfectly flat surface
    rough = recommend.tile_stat(plane, 10, "roughness")
    assert rough.shape == (4, 4) and np.allclose(rough, 0.0, atol=1e-9)
    assert np.all(recommend.tile_stat(plane, 10, "std") > 1.0)   # the plain std sees the tilt
    plane[:10, :10] = np.nan
    assert np.isnan(recommend.tile_stat(plane, 10, "mean")[0, 0]) and np.isfinite(recommend.tile_stat(plane, 10, "mean")[1, 1])
    with pytest.raises(ValueError):
        recommend.tile_stat(plane, 10, "median")


def test_grid_plan_uses_about_the_budget_and_ridge_recovers_a_linear_rule():
    rng = np.random.default_rng(1)
    valid = np.ones((12, 12), dtype=bool)
    grid = recommend.grid_plans(valid, rng.random(144), budget=0.11)
    assert grid["spacing_tiles"] == 3 and abs(grid["budget_actually_used"] - 1 / 9) < 1e-3 and abs(grid["capture"] - 1 / 9) < 0.02
    x = recommend.standardise(rng.normal(size=(300, 3)))
    coef = recommend.ridge_fit(x, x @ np.array([1.0, -2.0, 0.0]) + 3.0, alpha=1e-6)
    assert np.allclose(coef, [1.0, -2.0, 0.0, 3.0], atol=1e-3)
    assert np.allclose(recommend.rank01(np.array([5.0, 1.0, 3.0])), [1.0, 0.0, 0.5])


def test_ties_in_the_truth_do_not_reward_image_position():
    truth = np.zeros(200)
    truth[150:170] = 1.0                       # 10 % of the tiles hold anything, all late in raster order
    early_rows = -np.arange(200.0)             # a score that only prefers the first tiles
    assert recommend.evaluate(early_rows, truth)["recall_top_0.2_at_0.2"] == 0.0
    assert recommend.evaluate(truth, truth)["recall_top_0.2_at_0.1"] == 1.0
    assert recommend.top_tiles(np.array([3.0, 3.0, 3.0, 1.0, 0.0]), 0.2).sum() == 3   # ties at the cut all count
