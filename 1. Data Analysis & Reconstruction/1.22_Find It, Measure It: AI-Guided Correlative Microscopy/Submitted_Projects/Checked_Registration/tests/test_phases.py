import numpy as np
import pytest

from corrscope import phases

pytestmark = pytest.mark.smoke


def two_blobs(n=600, seed=0):
    rng = np.random.default_rng(seed)
    truth = (np.arange(n) % 3 == 0).astype(int)  # one third in class 1
    x = rng.normal(scale=0.3, size=(n, 2)) + np.where(truth[:, None] == 1, 3.0, 0.0)
    return x, truth


def test_kmeans_recovers_two_classes_and_their_fractions():
    x, truth = two_blobs()
    labels, centres, explained = phases.kmeans(x, 2, seed=1)
    assert phases.agreement(labels, truth) > 0.99
    assert centres[0, 0] < centres[1, 0] and explained > 0.9
    out = phases.stability(x, ks=(2, 3), seeds=(0, 1, 2), halves=np.arange(len(x)) < len(x) // 2)
    assert abs(out["2"]["fraction_mean"][1] - 1 / 3) < 0.01
    assert out["2"]["lowest_agreement_with_seed_0"] > 0.99 and out["2"]["agreement_across_halves"] > 0.99


def test_agreement_ignores_class_names_and_one_class_input_is_handled():
    a = np.array([0, 0, 1, 1, 2, 2])
    assert phases.agreement(a, np.array([2, 2, 0, 0, 1, 1])) == 1.0
    assert phases.agreement(np.zeros(6, dtype=int), a) == pytest.approx(1 / 3)
    assert phases.kappa(a, np.array([2, 2, 0, 0, 1, 1])) == pytest.approx(1.0)
    mostly = np.array([0] * 90 + [1] * 10)
    shuffled = np.random.default_rng(0).permutation(mostly)
    assert phases.agreement(mostly, shuffled) > 0.75 and abs(phases.kappa(mostly, shuffled)) < 0.25  # chance looks like agreement


def test_nmf_separates_two_spectra():
    rng = np.random.default_rng(0)
    spectra = np.zeros((2, 40))
    spectra[0, 5:10], spectra[1, 25:30] = 1.0, 1.0
    weights = rng.random((200, 2)) * 50
    w, h, residual = phases.nmf(rng.poisson(weights @ spectra).astype(float), 2, seed=0)
    assert residual < 0.2
    peak = sorted(int(np.argmax(row)) // 20 for row in h)
    assert peak == [0, 1]


def test_halves_agreement_matches_class_names_when_the_first_feature_ties():
    rng = np.random.default_rng(2)
    centres = np.array([[0.0, 0.0], [0.0, 5.0], [5.0, 0.0]])   # two classes share the first feature
    x = centres[rng.integers(3, size=900)] + rng.normal(scale=0.2, size=(900, 2))
    out = phases.stability(x, ks=(3,), seeds=(0, 1), halves=np.arange(900) < 450)
    assert out["3"]["agreement_across_halves"] > 0.99
