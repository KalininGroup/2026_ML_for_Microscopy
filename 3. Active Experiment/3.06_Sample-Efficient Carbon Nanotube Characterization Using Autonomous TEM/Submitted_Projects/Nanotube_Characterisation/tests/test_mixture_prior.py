"""Tests for the parametric-mixture prior (review recommendation 1).

The real specimen .toml files live in the external ``tem_cnt_data`` dataset
and are not committed here, so these tests synthesise a small training set
that follows the documented specimen format and the 0.85 x catalyst rule.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solution"))

import prior as P
from prior import (fit_mixture_prior, predict_mixture_prior, reference_quantiles,
                   MIXTURE_DEFAULTS, QUANTILES)


# True generator constants used to synthesise the fixture (recoverable by the fit).
TRUE_RATIO = 0.85
TRUE_SIGMA = 0.24
TRUE_DW_THR = 2.5
TRUE_DW_MULT = 1.35
TRUE_DW_COEF = 0.6


def _write_specimen(path, catalyst_nm, temperature_C, feed, time_min):
    """Write a specimen file whose true distribution follows the 0.85 rule."""
    main = TRUE_RATIO * catalyst_nm
    kinds = [{"d": (main, TRUE_SIGMA), "weight": 1.0}]
    if main < TRUE_DW_THR:
        kinds.append({"d": (TRUE_DW_MULT * main, TRUE_SIGMA),
                      "weight": TRUE_DW_COEF * feed})
    lines = [
        f"# reactor: catalyst_nm={catalyst_nm} temperature_C={temperature_C} "
        f"feed={feed} time_min={time_min}",
    ]
    for k in kinds:
        d0, d1 = k["d"]
        lines.append("[[cnt]]")
        lines.append(f'kind = [{{ d = [{d0}, {d1}], weight = {k["weight"]} }}]')
    path.write_text("\n".join(lines) + "\n")


def _make_training(tmp_path, n=12, seed=0):
    rng = np.random.default_rng(seed)
    train = tmp_path / "train"
    train.mkdir()
    for i in range(1, n + 1):
        catalyst = float(rng.uniform(1.2, 9.0))
        temp = float(rng.uniform(600, 950))
        feed = float(rng.uniform(0.3, 1.0))
        _write_specimen(train / f"S{i}.toml", round(catalyst, 3),
                        round(temp, 1), round(feed, 3), round(rng.uniform(10, 90), 1))
    return train


def test_predict_mixture_matches_reference_on_clean_specimen(tmp_path):
    # A specimen built with the exact defaults should be reproduced almost
    # perfectly when predicting with those same constants.
    _write_specimen(tmp_path / "S1.toml", catalyst_nm=4.0, temperature_C=800,
                    feed=0.8, time_min=30)
    truth = reference_quantiles(tmp_path / "S1.toml")
    model = {"params": dict(MIXTURE_DEFAULTS)}
    pred = predict_mixture_prior(model, "# reactor: catalyst_nm=4.0 feed=0.8")
    assert np.abs(pred - truth).mean() < 0.05


def test_fit_recovers_generator_constants(tmp_path):
    train = _make_training(tmp_path)
    model = fit_mixture_prior(train)
    p = model["params"]
    assert abs(p["catalyst_ratio"] - TRUE_RATIO) < 0.02
    assert abs(p["log_sigma"] - TRUE_SIGMA) < 0.03
    # The fitted prior should reproduce the training distributions closely.
    assert model["train_w1_nm"] < 0.15


def _relative_spread(q):
    """Interdecile range divided by the median (scale-free shape measure)."""
    lo, mid, hi = np.quantile(q, [0.1, 0.5, 0.9])
    return (hi - lo) / mid


def test_double_wall_peak_only_for_thin_main(tmp_path):
    model = {"params": dict(MIXTURE_DEFAULTS)}
    # Thin main peak (0.85 * 2.0 = 1.7 nm < 2.5): bimodal -> wider relative spread.
    thin = predict_mixture_prior(model, "# reactor: catalyst_nm=2.0 feed=1.0")
    # Wide main peak (0.85 * 9.0 = 7.65 nm): single log-normal population.
    wide = predict_mixture_prior(model, "# reactor: catalyst_nm=9.0 feed=1.0")
    # With no double-wall peak, feed must not change the distribution at all.
    wide_hi_feed = predict_mixture_prior(model, "# reactor: catalyst_nm=9.0 feed=0.2")
    assert np.allclose(wide, wide_hi_feed)
    # The second (double-wall) population widens the thin specimen's spread.
    assert _relative_spread(thin) > _relative_spread(wide) * 1.1
    # Feed does change the thin specimen (it sets the second-peak weight).
    thin_lo_feed = predict_mixture_prior(model, "# reactor: catalyst_nm=2.0 feed=0.2")
    assert not np.allclose(thin, thin_lo_feed)


def test_predict_accepts_vector_and_line(tmp_path):
    model = {"params": dict(MIXTURE_DEFAULTS)}
    # REACTOR_KEYS order: catalyst_nm, temperature_C, feed, time_min.
    vec = np.array([4.0, 800.0, 0.8, 30.0])
    from_vec = predict_mixture_prior(model, vec)
    from_line = predict_mixture_prior(
        model, "# reactor: catalyst_nm=4.0 temperature_C=800 feed=0.8 time_min=30")
    assert np.allclose(from_vec, from_line)


def test_quantiles_are_sorted_and_floored(tmp_path):
    model = {"params": dict(MIXTURE_DEFAULTS)}
    q = predict_mixture_prior(model, "# reactor: catalyst_nm=0.5 feed=1.0")
    assert q.shape == QUANTILES.shape
    assert np.all(np.diff(q) >= 0)
    assert q.min() >= 0.4


def test_piecewise_width_correction():
    from prior import correct_width_piecewise
    knots = [[1.0, 0.2], [3.0, 0.7], [8.0, 1.4]]
    w = np.array([1.0, 3.0, 8.0])
    out = correct_width_piecewise(w, knots)
    assert np.allclose(out, [1.2, 3.7, 9.4])
    # thin tubes below the first knot get the first correction (flat extrapolation)
    assert abs(correct_width_piecewise(np.array([0.5]), knots)[0] - 0.7) < 1e-9
    # empty knots -> unchanged
    assert np.allclose(correct_width_piecewise(w, []), w)
