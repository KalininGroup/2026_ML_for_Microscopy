import numpy as np

from force_recon.metrics import curve_errors, physical_measurements


def test_physical_measurements_definitions():
    # turn at sample 4; peak is on approach at sample 3; adhesion minimum on retract at sample 6
    f = np.array([[0.0, -0.2, 0.5, 3.0, 2.0, 0.2, -1.5, -0.3]], dtype=float)
    peak, adh = physical_measurements(f, turn_index=4)
    assert peak[0] == 3.0
    assert adh[0] == 1.5


def test_peak_ignores_higher_value_on_retract_and_adhesion_ignores_approach_minimum():
    f = np.array([[0.0, -5.0, 0.2, 1.0, 0.8, 2.5, -0.5, 0.1]], dtype=float)
    peak, adh = physical_measurements(f, turn_index=4)
    assert peak[0] == 1.0
    assert adh[0] == 0.5


def test_errors_zero_for_identical_prediction():
    rng = np.random.default_rng(0)
    orig = rng.normal(scale=2.0, size=(4, 30))
    e = curve_errors(orig.copy(), orig, turn_index=15)
    assert np.allclose(e["rmse"], 0.0)
    assert np.allclose(e["mae"], 0.0)
    assert np.allclose(e["peak_abs_err"], 0.0)
    assert np.allclose(e["adh_abs_err"], 0.0)
    assert np.allclose(e["r2"], 1.0)


def test_known_constant_error_values():
    orig = np.zeros((1, 21))
    orig[0, 5] = 4.0  # peak on approach
    orig[0, 13] = -2.0  # adhesion on retract
    pred = orig + 1.0
    e = curve_errors(pred, orig, turn_index=10)
    assert np.isclose(e["rmse"][0], 1.0)
    assert np.isclose(e["mae"][0], 1.0)
    assert np.isclose(e["peak_err"][0], 1.0)  # peak in pred is 5 vs 4
    # adhesion magnitude: pred min on retract is -1 => magnitude 1 vs 2 => error -1 in magnitude
    assert np.isclose(e["adh_err"][0], -1.0)
    assert np.isclose(e["peak_rel_pct"][0], 25.0)
    assert np.isclose(e["adh_rel_pct"][0], 50.0)
