import numpy as np
import pytest

from confstem.conformal import (
    clopper_pearson_upper,
    risk_control_threshold,
    risk_coverage_curve,
    split_conformal_quantile,
)
from confstem.features import image_features, noise_stats
from confstem.synth import lattice_scene, write_dataset
from confstem.pipeline import auroc, fit_logistic, score, split_by_group


# ------------------------------------------------------------- conformal
def test_clopper_pearson_bounds():
    assert clopper_pearson_upper(0, 10, 0.05) < 0.3
    assert clopper_pearson_upper(10, 10, 0.05) == 1.0
    assert clopper_pearson_upper(0, 0, 0.05) == 1.0
    # Monotonia en k
    assert clopper_pearson_upper(1, 20, 0.05) > clopper_pearson_upper(0, 20, 0.05)


def test_risk_control_returns_valid_threshold():
    rng = np.random.default_rng(0)
    # Scores altos => pocos fallos (modelo bueno).
    n = 400
    failures = rng.random(n) < 0.3
    scores = np.where(failures, rng.uniform(0, 0.5, n), rng.uniform(0.5, 1.0, n))
    res = risk_control_threshold(scores, failures, alphas=[0.2], delta=0.05, min_accept_frac=0.1)
    r = res[0.2]
    assert r["threshold"] is not None
    acc = scores >= r["threshold"]
    # La garantia es sobre la calibracion: el riesgo empirico <= cota superior
    # y la cota <= alfa.
    assert r["guaranteed_risk_upper"] <= 0.2 + 1e-9
    assert r["empirical_risk"] <= r["guaranteed_risk_upper"] + 1e-9
    assert acc.sum() == r["accepted"]


def test_split_select_and_certify():
    from confstem.conformal import certify_threshold, select_threshold

    rng = np.random.default_rng(2)
    n = 300
    failures = rng.random(n) < 0.2
    scores = np.where(failures, rng.uniform(0, 0.4, n), rng.uniform(0.6, 1.0, n))
    # Seleccion y certificacion en cortes distintos (aqui simulados con mitades).
    sel = slice(0, n // 2)
    cer = slice(n // 2, n)
    thr = select_threshold(scores[sel], failures[sel], alpha=0.2)
    assert thr is not None
    cert = certify_threshold(thr, scores[cer], failures[cer], alpha=0.2, delta=0.05)
    assert cert["guaranteed"] or cert["guaranteed_risk_upper"] > 0.2
    assert cert["empirical_risk"] <= cert["guaranteed_risk_upper"] + 1e-9


def test_split_risk_control_guarantee():
    from confstem.conformal import split_risk_control

    rng = np.random.default_rng(7)
    n = 600
    failures = rng.random(n) < 0.25
    scores = np.where(failures, rng.uniform(0, 0.45, n), rng.uniform(0.55, 1.0, n))
    sel, cal = slice(0, 300), slice(300, 600)
    res = split_risk_control(
        scores[sel], failures[sel], scores[cal], failures[cal],
        alpha=0.2, delta=0.05, min_accept_frac=0.1,
    )
    assert res["guaranteed"], res
    assert res["guaranteed_risk_upper"] <= 0.2
    # La cobertura en calibracion es coherente con el umbral.
    acc = scores[cal] >= res["threshold"]
    assert acc.sum() == res["accepted"]


def test_certify_none_threshold():
    from confstem.conformal import certify_threshold

    cert = certify_threshold(None, np.ones(10), np.zeros(10, bool), alpha=0.1)
    assert cert["guaranteed"] is False
    assert cert["threshold"] is None


def test_risk_control_impossible_gives_none():
    rng = np.random.default_rng(1)
    scores = rng.uniform(0, 1, 100)
    failures = rng.random(100) < 0.9  # casi todo falla
    res = risk_control_threshold(scores, failures, alphas=[0.1], delta=0.05, min_accept_frac=0.5)
    assert res[0.1]["threshold"] is None


def test_split_conformal_quantile():
    a = np.arange(100)
    q = split_conformal_quantile(a, delta=0.05)
    assert 90 <= q <= 100


def test_risk_coverage_curve_monotone_coverage():
    scores = np.linspace(0, 1, 50)
    failures = np.zeros(50, bool)
    cov, risk = risk_coverage_curve(scores, failures)
    assert np.all(np.diff(cov) > 0)
    assert np.all(risk == 0)


# --------------------------------------------------------------- features
def test_noise_stats_scales_with_noise():
    clean, _ = lattice_scene(noise=0.01, seed=3)
    noisy, _ = lattice_scene(noise=0.3, seed=3)
    s_clean, _ = noise_stats(clean)
    s_noisy, _ = noise_stats(noisy)
    assert s_noisy > 2 * s_clean


def test_stability_distinguishes_noisy():
    """Una imagen con demasiado ruido debe ser menos estable (o mas inestable)."""
    clean, _ = lattice_scene(noise=0.02, seed=5)
    noisy, _ = lattice_scene(noise=0.6, seed=5)
    f_clean = image_features(clean, seed=0)
    f_noisy = image_features(noisy, seed=0)
    # En la imagen muy ruidosa hay mas fraccion de columnas inestables o
    # deriva mayor (o ambas); no exigimos las dos por separado.
    unstable_clean = f_clean["frac_unstable"] + f_clean["drift_mean"]
    unstable_noisy = f_noisy["frac_unstable"] + f_noisy["drift_mean"]
    assert unstable_noisy >= unstable_clean


def test_features_keys_complete():
    image, _ = lattice_scene(seed=1)
    f = image_features(image, seed=0)
    for k in ("sigma_hat", "rho_hat_x", "n_detect", "persistence_mean", "drift_mean"):
        assert k in f
        assert np.isfinite(f[k])


# --------------------------------------------------------------- pipeline
def test_auroc_perfect_and_random():
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    pos = np.array([True, True, False, False])
    assert auroc(scores, pos) == 1.0
    assert auroc(scores, ~pos) == 0.0
    assert np.isnan(auroc(np.ones(4), np.ones(4, bool)))  # una sola clase


def test_logistic_separates_classes():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (50, 3)), rng.normal(3, 1, (50, 3))])
    y = np.array([0.0] * 50 + [1.0] * 50)
    model = fit_logistic(X, y, l2=0.1)
    s = score(model, X)
    assert (s[:50] < 0.5).mean() > 0.9
    assert (s[50:] > 0.5).mean() > 0.9


def test_split_by_group_never_mixes(tmp_path):
    out = write_dataset(tmp_path / "d", n_groups=12, variants=3, size=64)
    from confstem.pipeline import load_dataset

    samples = load_dataset(out)
    splits = split_by_group(samples, seed=0)
    groups = {k: {s["row"]["group_id"] for s in v} for k, v in splits.items()}
    # Ningun grupo aparece en dos splits.
    all_g = []
    for g in groups.values():
        all_g.extend(g)
    assert len(all_g) == len(set(all_g))
    assert all(len(g) > 0 for g in groups.values())


def test_write_dataset_format(tmp_path):
    out = write_dataset(tmp_path / "d", n_groups=4, variants=2, size=64)
    from confstem.pipeline import load_dataset

    samples = load_dataset(out)
    assert len(samples) == 8
    assert samples[0]["image"].shape == (64, 64)
    assert samples[0]["xy"].shape[1] == 2
