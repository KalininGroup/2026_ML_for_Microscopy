import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from afmtwin.markers import interp_operator  # noqa: E402
from afmtwin.programme import heat_hold_cool  # noqa: E402
from afmtwin.reduced import design, fit_lsq  # noqa: E402
from afmtwin.scan import ScanConfig, acquire, correct_fast, make_reference, reference_view  # noqa: E402
from afmtwin.truth import _backlash, run_truth  # noqa: E402


def test_backlash_is_hysteretic():
    u = np.r_[np.linspace(0, 10, 50), np.linspace(10, 0, 50)]
    y = _backlash(u, 4.0)
    assert abs(y[49] - 8.0) < 1e-9          # lags by half the width on the way up
    assert abs(y[-1] - 2.0) < 1e-9          # and stays offset on the way down


def test_thermal_steady_state_and_ordering():
    r = run_truth(heat_hold_cool("t", 30, 5, 60, 5, 2, 5), seed=0)
    i = np.searchsorted(r.t, r.programme.hold_windows[0][1])
    assert abs(r.T[i, 0] - 30) < 0.3                     # PI holds the stage at the setpoint
    assert r.T[i, 1] > r.T[i, 2] > 0 and r.T[i, 3] > 0   # heat flows outwards


def test_correction_roundtrip():
    cfg = ScanConfig(n_px=128)
    ref, o = make_reference(cfg, 1)

    def drift(t):
        return np.stack([20 + 0.2 * t, -5 + 0.05 * t, 3 + 0.1 * t], -1)

    z, tp, d = acquire(ref, o, cfg, drift, 0.0, np.random.default_rng(0))
    anchor = d.reshape(-1, 3).mean(0)[:2]
    c = correct_fast(z, cfg, d, anchor)
    ideal = reference_view(ref, o, cfg, anchor)
    ok = np.isfinite(c)
    raw_err = np.sqrt(np.mean((z - d[..., 2] - ideal) ** 2))
    cor_err = np.sqrt(np.mean((c[ok] - ideal[ok]) ** 2))
    assert cor_err < 0.5 * raw_err


def test_reduced_model_recovers_known_parameters():
    t = np.arange(0, 6000.0)
    u = np.interp(t, [0, 300, 900, 3000, 3600, 6000], [0, 0, 40, 40, 0, 0])
    taus = np.array([30.0, 600.0])
    F = design(t, u, taus)
    beta = np.array([[5.0, -3.0, 0.001, 0], [1.0, 2.0, 0.0, 0], [20.0, -10.0, 0.0, 0]])
    rng = np.random.default_rng(0)
    tq = np.sort(rng.uniform(100, 5900, 400))
    Op = interp_operator(t, tq)
    Y = Op @ (F @ beta.T) + rng.normal(0, 0.3, (len(tq), 3))
    f = fit_lsq(t, u, [(Op, Y[:, k]) for k in range(3)], M=2, n_starts=6)
    assert np.allclose(np.sort(f.taus), taus, rtol=0.1)
    assert np.allclose(f.beta[:, :2], beta[:, :2], atol=0.3)


def test_hybrid_input_carries_sensor_bias():
    """A constant sensor bias must not create a transient in the input forecast."""
    import numpy as np
    from afmtwin.reduced import hybrid_input, programme_to_input
    sp = np.concatenate([np.linspace(0, 30, 600), np.full(3000, 30.0)])
    g, tau, tc = 0.9, 120.0, 280.0
    u = programme_to_input(sp, g, tau, tc) + 0.25          # biased, noise-free sensor
    i0 = 2500
    fc = hybrid_input(u, sp, i0, g, tau, tc, mode="offset")
    assert np.max(np.abs(fc[i0:] - u[i0:])) < 1e-6
    relax = hybrid_input(u, sp, i0, g, tau, tc, mode="relax")
    assert np.max(np.abs(relax[i0:] - u[i0:])) > 0.2      # the old version relaxes away
