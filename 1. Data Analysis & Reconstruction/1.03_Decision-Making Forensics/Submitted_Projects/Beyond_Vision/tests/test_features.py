import numpy as np
import pytest

from dmf import dataset, features


def _synthetic():
    rng = np.random.default_rng(0)
    uniform = np.full((20, 20), 0.5) + rng.normal(0, 0.005, (20, 20))
    line = uniform.copy()
    line[:, 9:11] -= 0.3                       # thin dark vertical line on a flat background
    stripes = 0.5 + 0.25 * np.sin(2 * np.pi * np.arange(20) / 5.0)[None, :] * np.ones((20, 1))
    return {"uniform": uniform, "line": line, "stripes": stripes}


@pytest.mark.needs_raw_data
def test_features_are_finite_and_complete_on_real_candidates():
    patches = dataset.load_candidate_sets()["A"].patches[:10]
    f = features.content_features(patches)
    assert tuple(f) == features.CONTENT_FEATURES
    for name, values in f.items():
        assert values.shape == (10, 20), name
        assert np.isfinite(values).all(), name


@pytest.mark.needs_raw_data
def test_batch_shape_does_not_change_values():
    patches = dataset.load_candidate_sets()["A"].patches[:3]
    whole = features.content_features(patches)
    single = features.content_features(patches[1, 7])
    for name in features.CONTENT_FEATURES:
        assert np.isclose(whole[name][1, 7], single[name]), name


def test_synthetic_patches_order_as_intended():
    s = _synthetic()
    f = {k: features.content_features(v) for k, v in s.items()}
    assert f["line"]["ridge_dark"] > 10 * f["uniform"]["ridge_dark"]
    assert f["line"]["dark_tail"] > f["uniform"]["dark_tail"] + 0.2
    assert f["line"]["mad"] < 0.02 < f["stripes"]["mad"]        # bulk of a line patch is flat
    assert f["stripes"]["stripe_peak"] > f["line"]["stripe_peak"]
    assert f["stripes"]["stripe_peak"] > 0.5
    assert f["uniform"]["std"] < 0.01


@pytest.mark.needs_raw_data
def test_brightness_shift_changes_only_the_mean():
    patch = dataset.load_candidate_sets()["A"].patches[0, 0] * 0.5
    a, b = features.content_features(patch), features.content_features(patch + 0.2)
    assert np.isclose(b["mean"] - a["mean"], 0.2)
    for name in ("std", "mad", "dark_tail", "bright_tail", "grad_mean", "lap_var",
                 "ridge_dark", "stripe_peak", "coherence"):
        assert np.isclose(a[name], b[name]), name


@pytest.mark.needs_raw_data
def test_history_features_use_only_the_past():
    cs = dataset.load_candidate_sets()["A"]
    y = np.arange(10) % 20
    h = features.history_features(cs.positions[:10], y)
    assert np.all(h["dist_prev"][0] == 0)
    y2 = y.copy()
    y2[9] = (y2[9] + 1) % 20                     # changing the last choice must not change any row
    h2 = features.history_features(cs.positions[:10], y2)
    assert np.array_equal(h["dist_prev"], h2["dist_prev"])
    expected = np.linalg.norm(cs.positions[4] - cs.positions[3, y[3]], axis=1) / 20.0
    assert np.allclose(h["dist_prev"][4], expected)


def test_ridge_and_stripe_features_are_proxies_not_detectors():
    """Review round 2, R2-03: both features respond to more than their names suggest."""
    from run_feature_probe import probes

    f = {k: features.content_features(v) for k, v in probes().items()}
    ridge = {k: float(v["ridge_dark"]) for k, v in f.items()}
    stripe = {k: float(v["stripe_peak"]) for k, v in f.items()}
    assert ridge["flat"] == 0 and stripe["flat"] == 0
    # values found independently by the reviewer for the same synthetic images
    assert np.allclose([ridge["dark line"], ridge["bright line"], ridge["step edge"]], [0.10175, 0.05508, 0.13963], atol=1e-4)
    assert np.allclose([stripe["dark line"], stripe["bright line"], stripe["step edge"]], [0.75579, 0.75579, 0.67247], atol=1e-4)
    # positive curvature, not "dark line": a step edge and dense stripes score above an isolated dark line,
    # and a bright line (through its flanks) scores more than half as much
    assert ridge["sinusoidal stripes"] > ridge["step edge"] > ridge["dark line"] > ridge["bright line"] > 0.5 * ridge["dark line"]
    # spectral concentration, not periodicity: a single line or edge already scores above 0.6
    assert stripe["sinusoidal stripes"] > 0.99 and min(stripe["dark line"], stripe["step edge"]) > 0.6
    assert stripe["dark line"] == pytest.approx(stripe["bright line"])      # blind to polarity
