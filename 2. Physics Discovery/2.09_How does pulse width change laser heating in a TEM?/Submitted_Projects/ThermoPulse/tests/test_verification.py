"""Numerical verification (code correctness, not experimental validation).  Run:  python -m pytest -q tests"""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import laserheat as L

F = 0.1316  # any positive delivered-power factor; tests do not depend on its value


def end_val(r, w):
    return r["T_mean"][int(np.searchsorted(r["t"], w))]


def test_zero_power_stays_at_T0():
    for kind in ("WSe2/MoSe2", "WSe2/graphene", "MoSe2"):
        s = L.make_sample(kind)
        r = L.radial_response(s, 0.0, 10e-3, f_deliv=F)
        lm = L.lumped_from_radial(s, F)
        l = L.lumped_response(lm, 0.0, 10e-3)
        assert np.abs(r["T_mean"]).max() < 0.01 and np.abs(l["T_mean"]).max() < 0.01


def test_lumped_matches_analytic_square_pulse():
    m = L.Lumped(G=1e-7, C=1e-7 * 240e-6, A=0.11, eta=0.157, f=F)
    w, P = 300e-6, 9.2
    r = L.lumped_response(m, P, w, t_end=3e-3)
    t = r["t"]; Tinf = F * 0.11 * 0.157 * P * 1e-3 / m.G
    on = Tinf * (1 - np.exp(-np.minimum(t, w) / m.tau))
    exact = np.where(t <= w, on, on * np.exp(-(t - w) / m.tau))
    assert np.max(np.abs(r["T_mean"] - exact)) / exact.max() < 0.005


def test_gaussian_overlap_and_normalisation():
    a, b, R = 5.2e-6, 3.7e-6, 1.25e-6
    x = np.linspace(-R, R, 1601); X, Y = np.meshgrid(x, x)
    I = 2 / (np.pi * a * b) * np.exp(-2 * (X ** 2 / a ** 2 + Y ** 2 / b ** 2))
    brute = (I * (X ** 2 + Y ** 2 <= R ** 2)).sum() * (x[1] - x[0]) ** 2
    eta = L.beam_fraction_in_disk(R, a, b)
    assert abs(eta - brute) / brute < 0.005
    assert abs(L.beam_fraction_in_disk(1e-3, a, b) - 1) < 1e-6          # whole beam
    assert abs(L.beam_fraction_in_disk(R, a, a) - (1 - np.exp(-2 * R ** 2 / a ** 2))) < 1e-9


def test_radial_solver_vs_infinite_plate_gaussian():
    """Uniform free sheet, Gaussian source: T_c(t) = P/(4 pi K) ln(1 + 8 alpha t / w^2)."""
    g = L.Geometry(spot_a=5e-6, spot_b=5e-6, window_w=40e-3)
    K, c = 6e-7, 0.43                                   # SiNx-like sheet: W/K and J/m^2/K
    s = L.Sample("plate", absorptance=1.0, k_t=K, c_area=c)
    r = L.radial_response(s, 1.0, 5e-3, geom=g, support=False, t_end=5e-3, n_in=150, n_out=400)
    alpha, w = K / c, 5e-6
    t = r["t"]; m = (t > 2e-6) & (t <= 5e-3)
    exact = 1e-3 / (4 * np.pi * K) * np.log(1 + 8 * alpha * t[m] / w ** 2)
    assert np.max(np.abs(r["T_center"][m] - exact)) / exact.max() < 0.01


def test_energy_conservation():
    for w in (300e-6, 10e-3):
        r = L.radial_response(L.make_sample("WSe2/MoSe2"), 9.2, w, f_deliv=F, t_end=w + 20e-3, return_energy=True)
        assert abs(r["E_in"] - r["E_out"] - r["E_stored"]) / r["E_in"] < 0.01


def test_linearity_and_cw_convergence():
    s = L.make_sample("WSe2/MoSe2")
    a = end_val(L.radial_response(s, 4.6, 300e-6, f_deliv=F), 300e-6)
    b = end_val(L.radial_response(s, 9.2, 300e-6, f_deliv=F), 300e-6)
    assert abs(b / a - 2) < 1e-6
    cw = L.radial_response(s, 1.0, 0, cw=True, f_deliv=F)["T_mean"]
    long = end_val(L.radial_response(s, 1.0, 1.0, f_deliv=F, t_end=1.0), 1.0)
    assert abs(long - cw) / cw < 0.01


@pytest.mark.parametrize("kind", ["WSe2/MoSe2", "WSe2/graphene"])
def test_mesh_and_timestep_convergence(kind):
    s = L.make_sample(kind)
    def key(**kw):
        out = {}
        for w in (300e-6, 10e-3):
            r = L.radial_response(s, 9.2, w, f_deliv=F, t_end=w * 1.0001, **kw)
            i = int(np.searchsorted(r["t"], w))
            out[w] = (r["T_mean"][i], r["T_center"][i] - r["T_hole_edge"][i])
        return out[300e-6][0], out[10e-3][0], out[300e-6][0] / out[10e-3][0], out[300e-6][1]
    base = key()
    fine = key(n_in=151, n_out=520, dt0=5e-10, growth=1.015)
    for b, f_ in zip(base[:3], fine[:3]):
        assert abs(b - f_) / abs(f_) < 0.02
    assert abs(base[3] - fine[3]) < 2.0


def test_cw_refit_regression():
    s, e, _ = L.cw_slope_K_per_mW()
    assert 17.5 < s < 19.5 and e < 1.5
