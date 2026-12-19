"""Self-tests of the optics study on synthetic inputs only (no measured file is needed, the Hu map is never read).

    python scripts/optics_selftest.py           # prints one line per test, exit code 1 on failure
    python -m pytest -q scripts/optics_selftest.py

Covers: smoother exactness; the sawtooth identity behind control C2 (a symmetric-broadened jump at an integer keeps
its steepest rise at the integer while its maximum moves away); recovery of known landmarks through the full
Hu-like pipeline with both trackers (injection I0 of the protocol) and through the chemical-potential route;
status rules (not significant, window edge, ambiguous); the tunnelling censoring rule; the coarse-grid theory rule.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc  # noqa: E402

E_AXIS = np.linspace(1.7377855, 1.8088067, 1340)
NU_AXIS = (np.linspace(-6.0, 6.0, 601) - 0.02) / 1.34 * 0.8704 / 2.77 * 4.0


def test_local_poly_exact_on_cubic():
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0, 4, 300))
    y = 0.3 - 1.1 * x + 0.7 * x ** 2 - 0.2 * x ** 3
    xe = np.arange(0.5, 3.5, 0.01)
    lp = oc.local_poly(x, y, xe, 0.2, 3)
    assert np.allclose(lp["f"], 0.3 - 1.1 * xe + 0.7 * xe ** 2 - 0.2 * xe ** 3, atol=1e-8)
    assert np.allclose(lp["d1"], -1.1 + 1.4 * xe - 0.6 * xe ** 2, atol=1e-7)
    assert np.allclose(lp["d2"], 1.4 - 1.2 * xe, atol=1e-5)
    assert lp["sigma"] < 1e-4            # residuals are taken against a linear interpolation of the 0.01 grid


def test_local_poly_undefined_without_support():
    x = np.linspace(0, 1, 50)
    lp = oc.local_poly(x, x ** 2, np.array([-0.5, 0.0, 0.5, 1.0, 1.5]), 0.1, 3)
    assert np.isnan(lp["f"][[0, 1, 3, 4]]).all() and np.isfinite(lp["f"][2])


def test_sawtooth_identity_integer_locked():
    """Jump exactly at n: the onset stays at n up to -w^2/decay (second order, towards neutrality), while the
    maximum departs away from neutrality by an amount that grows with the width."""
    for w, lo, hi in ((0.03, 0.03, 0.09), (0.06, 0.07, 0.16), (0.12, 0.12, 0.26)):
        tr = oc.teeth_truth((1.0, 2.0, 3.0), w)
        for n in (1, 2, 3):
            assert abs(tr[n]["O"] - (n - w ** 2 / 0.8)) < 0.008, (w, n, tr[n])
            assert abs(tr[n]["O"] - n) < 0.022, (w, n, tr[n])
            assert lo < tr[n]["M"] - n < hi, (w, n, tr[n])


def test_value_landmarks_recover_truth():
    rng = np.random.default_rng(2)
    x = np.arange(-0.6, 4.6, 0.01876)
    jumps = (1.13, 1.95, 3.22)
    y = 2.0 * oc.teeth(x, jumps, 0.06) + 0.05 * rng.standard_normal(len(x))
    lms, _ = oc.curve_landmarks(x, y, "value", 0.10, 3)
    tr = oc.teeth_truth(jumps, 0.06)
    for n in (1, 2, 3):
        assert oc.usable(lms[n]["M"]) and oc.usable(lms[n]["O"]), lms[n]
        assert abs(lms[n]["M"]["pos"] - tr[n]["M"]) < 0.04, (n, lms[n]["M"], tr[n])
        assert abs(lms[n]["O"]["pos"] - tr[n]["O"]) < 0.04, (n, lms[n]["O"], tr[n])


def test_derivative_landmarks_recover_truth_on_irregular_samples():
    """Chemical-potential route: mu is the integral of the teeth; samples irregular like a digitised figure."""
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.uniform(0.008, 0.025, 260)) - 0.1
    fine = np.arange(-0.2, 4.6, 0.0005)
    jumps = (1.0, 2.0, 3.0)
    kappa_inv = 12.0 * oc.teeth(fine, jumps, 0.06) - 3.0
    mu = np.cumsum(kappa_inv) * 0.0005
    y = np.interp(x, fine, mu) + 0.0114 * rng.standard_normal(len(x))
    lms, _ = oc.curve_landmarks(x, y, "derivative", 0.10, 3)
    tr = oc.teeth_truth(jumps, 0.06)
    for n in (1, 2, 3):
        assert oc.usable(lms[n]["M"]), lms[n]
        assert abs(lms[n]["M"]["pos"] - tr[n]["M"]) < 0.04, (n, lms[n]["M"], tr[n])
        assert oc.usable(lms[n]["O"]) and abs(lms[n]["O"]["pos"] - n) < 0.05, (n, lms[n]["O"])


def test_status_rules():
    rng = np.random.default_rng(4)
    x = np.arange(-0.6, 4.6, 0.01876)
    # pure noise: the registered 3 x SE rule is lenient (a window maximum against a pointwise error), which is why
    # Amendment 1 adds a noise-calibrated probability; that one must not call pure noise significant
    hits_registered = hits_calibrated = 0
    for seed in range(8):
        y = 0.05 * np.random.default_rng(100 + seed).standard_normal(len(x))
        flat, _ = oc.curve_landmarks(x, y, "value", integers=(1, 2, 3), null_sims=300)
        hits_registered += sum(flat[n]["M"]["status"] == "valid" for n in (1, 2, 3))
        hits_calibrated += sum(oc.usable(flat[n]["M"]) and flat[n]["M"]["p_null"] < 0.01 for n in (1, 2, 3))
    assert hits_calibrated <= 1, hits_calibrated
    assert hits_registered >= hits_calibrated
    ramp, _ = oc.curve_landmarks(x, x.copy(), "value")
    assert ramp[2]["M"]["status"] == "censored (window edge)", ramp[2]
    twin = np.exp(-0.5 * ((x - 1.8) / 0.07) ** 2) + 0.8 * np.exp(-0.5 * ((x - 2.25) / 0.07) ** 2)
    amb, _ = oc.curve_landmarks(x, twin, "value")
    assert amb[2]["M"]["status"] == "ambiguous" and abs(amb[2]["M"]["pos"] - 1.8) < 0.01, amb[2]
    assert abs(amb[2]["M"]["alt"] - 2.25) < 0.01


def _synthetic_hu(seed, jumps_e, jumps_h, w=0.06, amp=1.5, noise=0.002):
    rng = np.random.default_rng(seed)
    shift = amp * (oc.teeth(NU_AXIS, jumps_e, w) + oc.teeth(-NU_AXIS, jumps_h, w))
    return oc.synthetic_map(E_AXIS, NU_AXIS, shift, rng, noise=noise)


def test_hu_pipeline_recovers_injected_landmarks_both_trackers():
    jumps_e, jumps_h = (1.10, 2.05, 3.20), (0.95, 2.15, 3.05)
    R = _synthetic_hu(5, jumps_e, jumps_h)
    for tracker in ("A", "B"):
        cfg = dict(oc.HU_DEFAULT, tracker=tracker)
        e_res = oc.hu_track(E_AXIS, R, cfg)
        assert np.mean(np.isfinite(e_res)) > 0.95, (tracker, np.mean(np.isfinite(e_res)))
        dE, _ = oc.hu_shift(NU_AXIS, e_res, cfg["span"])
        for side, jumps in ((+1, jumps_e), (-1, jumps_h)):
            lms, _ = oc.hu_landmarks(NU_AXIS, dE, side)
            tr = oc.teeth_truth(jumps, 0.06)
            for n in (1, 2, 3):
                assert oc.usable(lms[n]["M"]), (tracker, side, n, lms[n])
                assert abs(lms[n]["M"]["pos"] - tr[n]["M"]) < 0.05, (tracker, side, n, lms[n]["M"], tr[n])
                assert oc.usable(lms[n]["O"]), (tracker, side, n, lms[n])
                assert abs(lms[n]["O"]["pos"] - tr[n]["O"]) < 0.05, (tracker, side, n, lms[n]["O"], tr[n])


def test_hu_pipeline_null_is_not_called_significant():
    R = oc.synthetic_map(E_AXIS, NU_AXIS, np.zeros_like(NU_AXIS), np.random.default_rng(6))
    e_res = oc.hu_track(E_AXIS, R, oc.HU_DEFAULT)
    dE, _ = oc.hu_shift(NU_AXIS, e_res, 300)
    n_sig = 0
    for side in (+1, -1):
        lms, _ = oc.hu_landmarks(NU_AXIS, dE, side, null_sims=300)
        n_sig += sum(oc.usable(lms[n]["M"]) and lms[n]["M"]["p_null"] < 0.01 for n in (1, 2, 3))
    assert n_sig <= 1, n_sig


def test_shift_columns_moves_a_line():
    R = np.exp(-0.5 * ((E_AXIS[:, None] - 1.770) / 0.002) ** 2) * np.ones((1, 3))
    S = oc.shift_columns(E_AXIS, R, np.array([0.0, 1.5e-3, -2.0e-3]))
    peak = E_AXIS[np.argmax(S, axis=0)]
    assert np.allclose(peak - 1.770, [0.0, 1.5e-3, -2.0e-3], atol=6e-5)


def test_grid_landmarks_on_coarse_theory_like_curve():
    nu = np.round(np.arange(0, 4.01, 0.1), 1)
    y = np.where(nu > 2.0, 16.0, 0.0) - 3.0 * (nu - np.floor(nu))
    lm = oc.grid_landmarks(nu, y)
    assert abs(lm[2]["M"] - 2.05) < 0.02 and abs(lm[2]["O"] - 2.0) < 0.051, lm[2]
    gap = oc.grid_landmarks(np.delete(nu, 22), np.delete(y, 22))
    assert gap[2]["M"] is None and gap[1]["M"] is not None


def test_mu_el_convention():
    thf = dict(WAV=40.0, V=50.0)
    nu = np.array([0.0, 1.0]); n_f = np.array([0.5, 0.6]); mu = np.array([0.0, 30.0])
    f = 8 * (n_f - 0.5)
    assert np.allclose(oc.mu_el(nu, mu, n_f, thf), mu - 40.0 * f - 50.0 * (nu - f))


def test_tunnelling_censoring_rule():
    grid = [round(-4 + 0.1 * i, 1) for i in range(81)]
    ridge = [5.0] * 81
    for i, g in enumerate(grid):
        if g > 1.0:
            ridge[i] = -25.0                                   # interior jump at 1.05: valid
        if g > 2.0:
            ridge[i] = -59.8                                   # jump into the bound at 2.05: censored
    reset = [None] * 9; jump = [None] * 9; found = [0] * 9; cal = [None] * 9
    reset[5], jump[5], found[5], cal[5] = 1.05, 30.0, 9, 0.1
    reset[6], jump[6], found[6], cal[6] = 2.05, 34.8, 9, 0.0
    reset[3], jump[3], found[3], cal[3] = -1.45, 20.0, 6, 0.0   # found in 6 of 9: unstable
    fake = {"experiment": {"dev/scan": {"emax": 60.0, "T_K": 1.0, "ridge": {"nu": grid, "E": ridge},
                                        "default": {"reset": reset, "reset_jump": jump},
                                        "robust": {"reset": {"n_found": found}},
                                        "calibration_pm0p5V_range": {"reset": cal}}}}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "f.json"
        p.write_text(json.dumps(fake))
        r = oc.tunnelling_resets(p, scans=(("dev/scan", "fake"),))["dev/scan"]["resets"]
    assert r[1]["status"] == "valid" and r[2]["status"] == "censored (energy bound)" and r[-1]["status"] == "unstable"
    assert r[3]["status"] == "missing"


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print("PASS", t.__name__)
        except Exception as exc:                               # report every failure, then exit non-zero
            failed += 1
            print("FAIL", t.__name__, "->", repr(exc)[:400])
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
