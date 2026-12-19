"""The simpler methods: a robust model, the shape check alone inside the loop, and another voltage range."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mexpsimu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import report_threshold
import simpler_methods as simpler
import threshold_sweep
from sampling import GPModel

X = np.linspace(0, 6, 25)[:, None]
TRUE = np.sin(X[:, 0])


@pytest.mark.parametrize("kind", simpler.WEIGHTS)
def test_weights_fall_with_the_distance_from_the_prediction(kind):
    weights = simpler.WEIGHTS[kind](np.array([0.0, 1.0, 3.0, 8.0]))
    assert list(weights[:2]) == [1, 1] and 1 > weights[2] > weights[3] > 0
    assert simpler.WEIGHTS["Student-t"](np.array([8.0]))[0] == pytest.approx(5 / 68)
    assert simpler.WEIGHTS["Huber"](np.array([8.0]))[0] == pytest.approx(1.345 / 8)


def test_leave_one_out_agrees_with_really_leaving_one_out():
    y = TRUE + np.random.default_rng(0).normal(0, 0.1, 25)
    model = simpler.RobustGP("Huber")
    added = np.linspace(0, 0.5, 25)
    gp = model.solve(X, y, added, tune=True)
    error, spread = simpler.leave_one_out(gp, y, added)
    keep = np.arange(25) != 7
    other = simpler.GaussianProcessRegressor(gp.kernel_, alpha=1e-10 + added[keep], optimizer=None).fit(X[keep], y[keep])
    mean, std = other.predict(X[7:8], return_std=True)
    assert error[7] == pytest.approx(y[7] - mean[0], abs=1e-6) and spread[7] == pytest.approx(std[0], abs=1e-6)


@pytest.mark.parametrize("kind", simpler.WEIGHTS)
def test_a_bad_reading_hardly_moves_the_robust_map(kind):
    y = TRUE + np.random.default_rng(1).normal(0, 0.03, 25)
    y[12] -= 8
    plain, robust = GPModel(), simpler.RobustGP(kind)
    plain.fit(X, y); robust.fit(X, y)
    error = lambda model: np.sqrt(np.mean((model.predict(X)[0] - TRUE) ** 2))
    assert error(robust) < 0.5 * error(plain)
    assert robust.weights[12] < {"Student-t": 0.1, "Huber": 0.5}[kind]  # Huber's weights fall more slowly
    assert robust.weights.argmin() == 12


def test_without_bad_readings_the_robust_model_is_about_the_same():
    y = TRUE + np.random.default_rng(2).normal(0, 0.03, 25)
    plain, robust = GPModel(), simpler.RobustGP("Student-t")
    plain.fit(X, y); robust.fit(X, y)
    assert np.abs(robust.predict(X)[0] - plain.predict(X)[0]).max() < 0.1
    assert robust.predict(X)[1].shape == (25,) and (robust.predict(X)[1] > 0).all()


@pytest.fixture(scope="module")
def spread_100():
    return {(row["method"], row["volts"]): row for row in simpler.trial(("spread", 100))}


def test_one_scan_gives_every_method_the_same_artifacts(spread_100):
    assert list(spread_100) == [(method, simpler.VOLTS) for method in simpler.METHODS] + [(m, simpler.OTHER_VOLTS) for m in ("no checks", "four checks")]
    assert len({row["injected"] for row in spread_100.values()}) == 1


def test_no_checks_and_four_checks_repeat_the_threshold_sweep(spread_100):
    known = next(r for r in report_threshold.load() if (r["z"], r["strategy"], r["seed"]) == ("3.0", "spread", "100"))
    plain, checked = spread_100["no checks", simpler.VOLTS], spread_100["four checks", simpler.VOLTS]
    assert plain["map_error"] == pytest.approx(float(known["plain_error"]), rel=1e-3)
    assert checked["map_error"] == pytest.approx(float(known["map_error"]), rel=1e-3)
    assert (checked["caught"], checked["false_alarms"], checked["extra"]) == (
        int(known["caught"]), int(known["false_alarms"]), int(known["neighbours"]) + int(known["repeats"]))


def test_the_shape_check_alone_spends_nothing_on_checking(spread_100):
    row = spread_100["shape check only", simpler.VOLTS]
    assert row["extra"] == 0 and row["confirmed_given"] == 0


def test_the_saved_scans_are_those_of_the_threshold_sweep():
    """With other package versions a few scans choose other pixels; then the methods would not see the same data."""
    sweep = {(r["strategy"], r["seed"]): r for r in report_threshold.load() if float(r["z"]) == 3.0}
    saved = [r for r in simpler.load() if r["volts"] == str(simpler.VOLTS)]
    for method, error in (("no checks", "plain_error"), ("four checks", "map_error")):
        rows = {(r["strategy"], r["seed"]): r for r in saved if r["method"] == method}
        assert rows.keys() == sweep.keys()
        assert max(abs(float(rows[key]["map_error"]) - float(sweep[key][error])) for key in sweep) < 1e-6
    assert all(r["injected"] == sweep[r["strategy"], r["seed"]]["injected"] for r in saved)
