import numpy as np
import pytest
from scipy.integrate import solve_ivp

from drifttwin import correct as C
from drifttwin import scan
from drifttwin.evaluate import calibrate
from drifttwin.instrument import load_config, perturb_config, simulate
from drifttwin.observe import Observations, observe
from drifttwin.programme import Programme
from drifttwin.twin import NODES, Twin, identify


def test_programme_knots_and_rates():
    p = Programme.simple(setpoint_C=60, rate_C_per_min=5, hold_min=30, post_min=10, pre_hold_min=10)
    kt, kT, lab = p.knots()
    assert lab == ["pre", "heat", "hold", "cool", "rest"]
    assert np.allclose(np.diff(kt) / 60, [10, 7, 30, 7, 10])
    assert p.setpoint(10 * 60 + 3.5 * 60) == pytest.approx(42.5)
    assert set(p.phase(np.array([0, 700, 1500]))) == {"pre", "heat", "hold"}


def test_programmes_kept_separate_from_model():
    for name in ["A_calibration", "B_fast_short", "C_slow_long", "D_repeat_cycles", "E_staircase"]:
        p = Programme.load(name)
        assert p.duration_s > 3600 and p.role


def test_isothermal_run_has_only_small_drift():
    p = Programme(name="iso", T_start_C=25, pre_hold_min=60, steps=[])
    r = simulate(p, seed=0)
    # room-temperature drift: a few nm per minute at most
    v = np.abs(np.diff(r.d[:2], axis=1)).max() * 60
    assert np.hypot(*r.d[:2, -1]) < 80 and v < 30


def test_heating_orders_nodes_and_cooling_is_passive():
    p = Programme.simple(setpoint_C=60, rate_C_per_min=20, hold_min=30, post_min=30)
    r = simulate(p, seed=0)
    k = int(p.knots()[0][2]) + 600
    assert r.node("H")[k] > r.node("S")[k] > r.node("B2")[k] > r.node("G1")[k] > r.node("P")[k]
    kt, kT, lab = p.knots(); ic = lab.index("cool")
    # heater cannot follow a 20 C/min cooling ramp: lags the setpoint
    end = int(kt[ic + 1])
    assert r.node("H")[end] > r.setpoint[end] + 3
    assert r.power.min() >= 0


def test_twin_discretisation_matches_ode():
    tw = Twin(logmult=np.random.default_rng(0).normal(0, 0.3, 16))
    dH = np.r_[np.zeros(10), np.full(600, 30.0)]
    T = tw.simulate(dH)
    A, b = tw.matrices()
    sol = solve_ivp(lambda t, x: A @ x + b * 30.0, (10, 600), np.zeros(7), rtol=1e-9, atol=1e-9, t_eval=[600])
    assert np.allclose(T[:, 600], sol.y[:, 0], atol=1e-5)


def _synthetic_obs(tw, dH, D, sensors=("B1", "G2"), fix_every=32):
    T = tw.simulate(dH)
    tw.D = D
    d = tw.drift(T, dH)
    t = np.arange(len(dH), dtype=float)
    ix = {k: i for i, k in enumerate(NODES)}
    sens = {"B1": T[ix["B"]] + 22, "G2": T[ix["G"]] + 22}
    fi = np.arange(fix_every, len(t), fix_every)
    return Observations(t=t, H=dH + 25, sensors={k: sens[k] for k in sensors}, f0_t=None, f0=None,
                        zline=d[2], zline_sigma=1.0, fix_idx=fi, fix=d[:, fi], fix_sigma=np.ones(3),
                        setpoint=dH + 25), d


def test_identification_recovers_a_twin_generated_response():
    rng = np.random.default_rng(1)
    true = Twin(logmult=rng.normal(0, 0.4, 16))
    D = np.zeros((3, 7)); D[0, :3] = [20, 60, 80]; D[1, 3] = 150; D[2, [1, 2, 3]] = [100, 180, -900]
    p = Programme.load("A_calibration")
    dH = p.setpoint(np.arange(int(p.duration_s) + 1.0)) - 25
    obs, d = _synthetic_obs(true, dH, D)
    tw = identify(obs, prior_sd=2.0)
    pred = tw.drift(tw.simulate(dH), dH)
    assert np.sqrt(np.mean((pred - d) ** 2)) < 0.02 * np.sqrt(np.mean(d ** 2)) + 5


def test_baselines_on_linear_drift():
    t = np.arange(2000.0)
    d = np.vstack([0.5 * t, -0.2 * t, 0.1 * t])
    fi = np.arange(256, 2000, 256)
    obs = Observations(t=t, H=np.full(2000, 25.0), sensors={}, f0_t=None, f0=None, zline=None, zline_sigma=1,
                       fix_idx=fi, fix=d[:, fi], fix_sigma=np.ones(3), setpoint=np.full(2000, 25.0))
    off = C.offset_tracking(obs)
    assert np.allclose(off[:, 600], d[:, 512])
    lin = C.linear_extrapolation(obs)
    assert np.allclose(lin[:, 1000], 0.5 * np.array([1, -0.4, 0.2]) * 1000.25)


def test_kalman_is_causal():
    """Changing anything after step k must not change the correction applied at step k."""
    cfg = load_config()
    run = simulate(Programme.load("B_fast_short"), cfg, seed=3)
    cal = calibrate(cfg, seed=1, grid=False)
    obs = observe(run, sensors=cal.sensors, seed=3)
    c1 = C.kalman(obs, cal.twin, **cal.kf)
    k = 2000
    obs.fix[:, obs.fix_idx > k] += 500.0
    obs.zline[k + 1:] += 300.0
    for v in obs.sensors.values():
        v[k + 1:] += 5.0
    obs.H[k + 1:] += 5.0
    c2 = C.kalman(obs, cal.twin, **cal.kf)
    assert np.allclose(c1[:, :k + 1], c2[:, :k + 1])
    assert not np.allclose(c1[:, k + 2:], c2[:, k + 2:])


def test_calibration_only_reads_programme_A(monkeypatch):
    seen = []
    orig = Programme.load.__func__

    def spy(cls, name):
        seen.append(str(name)); return orig(cls, name)
    monkeypatch.setattr(Programme, "load", classmethod(spy))
    calibrate(load_config(), seed=1, grid=False)
    assert seen == ["A_calibration"]


def test_render_zero_and_shift():
    s = scan.Sample(); r = scan.Raster(pixels=64, size_nm=5000)
    t = np.arange(200.0)
    ref = scan.reference(s, r)
    img0 = scan.render(s, r, 0, t, np.zeros((3, 200)), noise_nm=0)
    assert np.allclose(img0, ref, atol=1e-9)
    px = 5000 / 64
    shift = np.zeros((3, 200)); shift[0] = px * 3; shift[2] = 7.0
    img = scan.render(s, r, 0, t, shift, noise_nm=0)
    assert np.allclose(img[:, 3:], ref[:, :-3] + 7.0, atol=1e-6)


def test_flatten_keeps_pillar_height():
    s = scan.Sample(); r = scan.Raster(pixels=128)
    ref = scan.reference(s, r)
    tilt = np.linspace(0, 50, 128)[:, None] + np.linspace(0, 10, 128)[None]
    assert scan.step_height(scan.flatten(ref + tilt)) == pytest.approx(20.0, abs=1.0)


def test_perturbed_instruments_differ_but_stay_physical():
    a = perturb_config(load_config(), 1); b = perturb_config(load_config(), 2)
    assert a["links"] != b["links"]
    r = simulate(Programme.load("C_slow_long"), a, seed=0)
    assert np.isfinite(r.d).all() and r.T.max() < 80


def test_frame_metrics_separate_shape_and_offset():
    from drifttwin.evaluate import frame_metrics
    e = np.zeros((3, 256)); e[0] += 30.0          # pure offset: straight but off target
    shape, off, on = frame_metrics(e)
    assert shape < 1e-9 and abs(off - 30) < 1e-9 and abs(on - 30) < 1e-9
    e[1] = np.linspace(-5, 5, 256)                 # add shear: shape grows, offset unchanged
    shape, off, on = frame_metrics(e)
    assert 4.9 < shape < 5.1 and abs(off - 30) < 1e-9


def test_heater_history_recovers_a_linear_filter_response():
    """If drift is exactly a weighted sum of heater low-pass copies, the comparator fits it."""
    t = np.arange(6000.0)
    H = 25 + np.clip((t - 300) / 10, 0, 40) - np.clip((t - 3000) / 30, 0, 40)
    F, _ = C._hh_features(H - H[0], C.HH_TAUS_S)
    W = np.zeros((3, F.shape[0])); W[0, 4] = 20.0; W[1, 7] = -12.0; W[2, 2] = 5.0
    d = W @ F
    fi = np.arange(32, 6000, 32)
    obs = Observations(t=t, H=H, sensors={}, f0_t=None, f0=None, zline=None, zline_sigma=1,
                       fix_idx=fi, fix=d[:, fi], fix_sigma=np.ones(3), setpoint=H)
    hh = C.HeaterHistory(ridge=1e-6).fit(obs)
    assert np.max(np.abs(hh.raw(obs) - d)) < 1.0


def test_fitted_models_round_trip():
    """Every fitted quantity is saved: a reloaded calibration reproduces the same corrections."""
    import json
    from drifttwin.models import from_dict, to_dict
    from drifttwin.evaluate import realtime
    cfg = load_config()
    cal = calibrate(cfg, seed=1, grid=False)
    cal2 = from_dict(json.loads(json.dumps(to_dict(cal), default=float)))
    run = simulate(Programme.load("B_fast_short"), cfg, seed=3)
    obs = observe(run, sensors=cal.sensors, seed=3)
    r1, _ = realtime(run, obs, cal); r2, _ = realtime(run, obs, cal2)
    for m in r1:
        assert np.allclose(r1[m], r2[m], atol=1e-6), m


def test_weighted_reanchor_limits():
    """Noise-weighted re-anchoring: tiny reference noise = full reset; huge noise = ignore the fix."""
    t = np.arange(1000.0); p = np.zeros((3, 1000)); fi = np.array([100, 500]); fx = np.array([[10.0, 20.0]] * 3)
    full = C.rw_offsets(p, fi, fx, t, q=np.full(3, 1.0), sigma=1e-6)
    none = C.rw_offsets(p, fi, fx, t, q=np.full(3, 1e-9), sigma=1e6)
    assert abs(full[0, 600] - 20) < 1e-6 and abs(full[0, 200] - 10) < 1e-6 and abs(none[0, 600]) < 1e-6
    assert np.all(full[:, :100] == 0)      # causal: nothing before the first fix


def test_strip_registration_recovers_known_shift():
    from drifttwin import strips as ST, scan
    ras = scan.Raster(); px = ras.size_nm / ras.pixels; smp = scan.Sample()
    T = ST.template(smp, ras)
    info = ST.choose(T, px, np.random.default_rng(0), mode="selected", margin_min=0.0)
    x, y = ras.coords()
    strip = np.stack([smp.height_at(x - 12.0, np.full_like(x, y[info["r0"] + i] - 7.0)) for i in range(ST.STRIP_ROWS)])
    ex, ey, ok, _ = ST.register(strip, T, info["r0"], px)
    assert ok and abs(ex - 12.0) < 1.0 and abs(ey - 7.0) < 1.0


def test_strip_acceptance_counts_rejections():
    from drifttwin.strips import acceptance
    visits = [dict(accepted=True, err_nm=0.3), dict(accepted=False, err_nm=float("nan")),
              dict(accepted=True, err_nm=0.5), dict(accepted=True, err_nm=0.4)]
    assert acceptance(visits) == 0.75
