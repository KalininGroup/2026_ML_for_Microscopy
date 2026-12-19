import numpy as np
import pytest

from force_recon.sampling import (importance_mask, make_mask, retained_count,
                                  uniform_mask)


@pytest.mark.parametrize("samples,frac,expected", [(166, 0.5, 83), (166, 0.25, 42), (166, 0.1, 17), (166, 0.05, 8),
                                                   (300, 0.5, 150), (300, 0.25, 75), (300, 0.1, 30), (300, 0.05, 15),
                                                   (612, 0.5, 306), (612, 0.25, 153), (612, 0.1, 61), (612, 0.05, 31)])
def test_retained_counts(samples, frac, expected):
    assert retained_count(samples, frac) == expected


@pytest.mark.parametrize("samples", [166, 300, 612])
@pytest.mark.parametrize("frac", [0.5, 0.25, 0.1, 0.05])
def test_uniform_masks_are_sorted_unique_with_endpoints(samples, frac):
    k = retained_count(samples, frac)
    m = uniform_mask(samples, k)
    assert len(m) == k and len(np.unique(m)) == k
    assert np.all(np.diff(m) > 0)
    assert m[0] == 0 and m[-1] == samples - 1


def _toy_basis(samples=100, r=3):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(500, samples))
    # add strong localized variation near indices 50..59 to emulate contact/adhesion structure
    for j in range(r):
        X[:, 50 + 2 * j: 62 + 2 * j] += (3 + j) * np.sin(np.linspace(0, np.pi, 12))[None, :]
    Xc = X - X.mean(0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return vt[:r].T


def test_importance_mask_is_training_derived_and_deterministic():
    U = _toy_basis(166, 4)
    m1 = importance_mask(U, 17)
    m2 = importance_mask(U.copy(), 17)
    assert np.array_equal(m1, m2)
    assert len(m1) == 17 and len(np.unique(m1)) == 17 and np.all(np.diff(m1) > 0)
    assert m1[0] == 0 and m1[-1] == 165
    # endpoints anchored; k=2 is always the endpoints
    assert np.array_equal(importance_mask(U, 2), np.array([0, 165]))


def test_importance_mask_targets_informative_rows():
    samples = 80
    U = np.zeros((samples, 2))
    U[10:16, 0] = 1.0
    U[40:44, 1] = 1.0
    U[:, 0] /= np.linalg.norm(U[:, 0]); U[:, 1] /= np.linalg.norm(U[:, 1])
    m = importance_mask(U, 4)
    # both retained interior points must come from the informative blocks
    assert set(m[1:-1].tolist()) <= set(range(10, 16)) | set(range(40, 44))
    assert len(m) == 4


def test_make_mask_requires_basis_only_for_importance():
    with pytest.raises(ValueError):
        make_mask(166, 17, "importance", None)
    with pytest.raises(ValueError):
        make_mask(166, 17, "bogus", None)
    m = make_mask(166, 17, "uniform")
    assert len(m) == 17


def test_importance_mask_is_independent_of_test_curves():
    # The importance-mask function accepts only the training basis and k; test curves cannot enter.
    import inspect
    sig = inspect.signature(importance_mask)
    assert list(sig.parameters) == ["basis", "k"]
    U = _toy_basis(120, 5)
    m_before = importance_mask(U, 20)
    # simulate drawing arbitrary test data; the mask is unchanged
    _ = np.random.default_rng(123).normal(size=(10, 120))
    m_after = importance_mask(U, 20)
    assert np.array_equal(m_before, m_after)
