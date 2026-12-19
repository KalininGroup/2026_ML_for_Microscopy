"""Guards on the contract. These must pass before anyone merges to main."""
import numpy as np
import pytest
from ch_team.interfaces import AxisFit, Features, Prediction, NOMINAL_DV


def test_axisfit_default_is_the_baseline_assumption():
    a = AxisFit()
    gate = np.linspace(-38.0, 38.0, 101)
    assert np.allclose(a.nu(gate), gate / NOMINAL_DV)


def test_axisfit_inverts_the_generator_gate_map():
    a = AxisFit(v_cnp=0.9, dv_per_nu=10.07, c_nl=0.1)
    nu = np.linspace(-4, 4, 33)
    gate = a.v_cnp + nu * a.dv_per_nu + a.c_nl * nu**2
    assert np.allclose(a.nu(gate), nu, atol=1e-9)


def test_axisfit_bias_shift_shape_and_sign():
    a = AxisFit(de0=1.0, gamma_tip=0.5)
    w = a.true_bias(np.array([0.0, 10.0]), np.array([0.0, 2.0]))
    assert w.shape == (2, 2)
    assert w[0, 0] == pytest.approx(-1.0)          # V - dE0
    assert w[0, 1] == pytest.approx(-2.0)          # V - dE0 - gamma_tip*nu


def test_features_length_guard():
    with pytest.raises(ValueError):
        Features(vector=np.zeros(3), names=("a", "b"))


def test_prediction_row_omits_missing_sigmas():
    assert set(Prediction(1.06, 6.0, 0.8).row("pe_0001")) == {"id", "theta", "eps", "w0w1"}
    assert "theta_sigma" in Prediction(1.06, 6.0, 0.8, theta_sigma=0.02).row("pe_0001")


def test_simulate_round_trips_the_true_axes():
    """The generator's own nu_true must be reproduced by the labelled AxisFit (zero error)."""
    from ch_team import simulate
    from ch_team.nuisance import axis_error
    it = simulate.draw(2, "hard", "miscalibrated", seed=991)[0]
    e = axis_error(it.axes, it)
    assert e["nu_max"] < 1e-9, e
    assert abs(e["d_v_cnp"]) < 1e-12


def test_baseline_axes_are_badly_wrong_on_hard_miscalibrated():
    """Guards the premise of the whole entry: the nominal calibration is unusable at hard."""
    from ch_team import simulate
    from ch_team.nuisance import axis_error, baseline_axes
    it = simulate.draw(2, "hard", "miscalibrated", seed=991)[0]
    assert axis_error(baseline_axes(it.pe), it)["nu_max"] > 0.151   # beyond max_nu_gap
