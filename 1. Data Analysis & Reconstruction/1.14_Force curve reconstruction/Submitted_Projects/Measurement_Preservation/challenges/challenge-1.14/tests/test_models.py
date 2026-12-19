import numpy as np
import pytest
from scipy.interpolate import CubicSpline, PchipInterpolator

from force_recon.models import (fit_pca, pca_reconstruct, reconstruct,
                                select_pca_hyperparams)
from force_recon.sampling import importance_mask, uniform_mask


def _low_rank_curves(n=300, samples=120, rank=3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, samples)
    base = np.stack([np.sin(np.pi * t), np.sin(2 * np.pi * t), np.exp(-((t - 0.5) / 0.08) ** 2),
                     np.exp(-((t - 0.65) / 0.12) ** 2)], axis=1)[:, :rank]
    coeff = rng.normal(size=(n, rank))
    X = 2.0 + coeff @ base.T
    return X, base, coeff


def test_pca_recovers_exact_low_rank_curves_from_few_samples():
    X, _, _ = _low_rank_curves(n=400, samples=120, rank=3, seed=1)
    train, test = X[:300], X[300:320]
    model = fit_pca(train, n_components=6)
    assert model["basis"].shape == (120, 6)
    # orthonormal columns
    assert np.allclose(model["basis"].T @ model["basis"], np.eye(6), atol=1e-8)
    mask = uniform_mask(120, 8)
    pred = pca_reconstruct(test[:, mask], mask, model, rank=3, ridge=1e-10)
    assert pred.shape == test.shape
    assert np.max(np.abs(pred - test)) < 1e-5


def test_pca_prediction_only_uses_retained_samples():
    X, _, _ = _low_rank_curves(n=200, samples=100, rank=2, seed=2)
    model = fit_pca(X, 4)
    mask = uniform_mask(100, 12)
    test = X[:5].copy()
    obs = test[:, mask].copy()
    p1 = pca_reconstruct(obs, mask, model, 3, 1e-4)
    # corrupt unobserved samples of the "original": reconstruction from observed values must be identical
    test_corrupt = test.copy()
    unseen = np.setdiff1d(np.arange(100), mask)
    test_corrupt[:, unseen] += 999.0
    p2 = pca_reconstruct(test_corrupt[:, mask], mask, model, 3, 1e-4)
    assert np.array_equal(p1, p2)


def test_linear_is_exact_for_linear_curves_and_interpolates():
    samples = 60
    x = np.arange(samples, dtype=float)
    curves = np.stack([2 * x + 1, -0.5 * x + 3])
    mask = uniform_mask(samples, 7)
    pred = reconstruct("linear", curves, mask)
    assert np.allclose(pred, curves, atol=1e-12)


@pytest.mark.parametrize("method,cls", [("pchip", PchipInterpolator), ("cubic", CubicSpline)])
def test_interpolation_methods_pass_through_retained_samples(method, cls):
    rng = np.random.default_rng(3)
    orig = rng.normal(size=(5, 80))
    mask = np.array([0, 7, 19, 33, 48, 61, 79])
    pred = reconstruct(method, orig, mask)
    assert pred.shape == orig.shape
    assert np.allclose(pred[:, mask], orig[:, mask], atol=1e-10)


def test_unknown_method_rejected():
    orig = np.zeros((2, 20))
    with pytest.raises(ValueError):
        reconstruct("magic", orig, np.array([0, 19]))


def test_hyperparameter_selection_uses_only_validation_matrix():
    X, _, _ = _low_rank_curves(n=300, samples=100, rank=3, seed=4)
    model = fit_pca(X[:200], 8)
    mask = uniform_mask(100, 16)
    hp = select_pca_hyperparams(model, X[200:], mask, [2, 4, 8], [1e-6, 1e-3, 0.1])
    assert 1 <= hp["rank"] <= 8 and hp["ridge"] in (1e-6, 1e-3, 0.1)
    assert np.isfinite(hp["val_rmse"])
    # deterministic
    hp2 = select_pca_hyperparams(model, X[200:], mask, [2, 4, 8], [1e-6, 1e-3, 0.1])
    assert hp == hp2


def test_importance_mask_from_pca_basis_runs():
    X, _, _ = _low_rank_curves(n=300, samples=100, rank=3, seed=5)
    model = fit_pca(X[:200], 8)
    mask = importance_mask(model["basis"], 12)
    assert len(mask) == 12 and mask[0] == 0 and mask[-1] == 99
