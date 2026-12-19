"""Known-answer tests: analytic theory and black-box observable extractors on synthetic signals."""

import math

import numpy as np
import pytest

from mic3 import physics as P
from mic3.instrument import observables as ob
from mic3.instrument.synthetic import SyntheticTEM


def test_wavelength_and_relativistic_factor():
    assert P.wavelength_A(200) == pytest.approx(0.025079, rel=1e-4)
    assert P.wavelength_A(300) == pytest.approx(0.019687, rel=1e-4)
    assert P.wavelength_A(80) == pytest.approx(0.041757, rel=1e-4)
    assert P.relativistic_chromatic_factor(200) == pytest.approx(1.1636, rel=1e-3)


def test_focal_spread_conventions():
    # pure energy term, non-relativistic: Cc * (dE_fwhm / 2.3548) / E
    d = P.focal_spread_A(1.0, 2.3548200450309493, 100, relativistic=False)
    assert d == pytest.approx(1e7 * 1 / 1e5, rel=1e-9)
    # FWHM-as-rms mistake inflates by 2.3548
    assert P.focal_spread_A(1.2, 0.7, 200, dE_is_fwhm=False) / P.focal_spread_A(1.2, 0.7, 200) == pytest.approx(
        2.35482, rel=1e-4)
    d = P.focal_spread_A(1.2, 0.7, 200, 1e-6, 5e-7)
    assert 25 < d < 30
    lam = P.wavelength_A(200)
    assert P.temporal_envelope(1 / P.information_limit_A(d, lam), d, lam) == pytest.approx(math.exp(-2), rel=1e-9)


def test_ctf_zeros_satisfy_chi_equals_n_pi():
    lam = P.wavelength_A(200)
    zs = P.ctf_zeros(-1000.0, 1.2e7, lam, k_max=0.6)
    chis = P.chi(zs, -1000.0, 1.2e7, lam)
    assert np.allclose(np.sin(chis), 0, atol=1e-9)
    # closed form for chi = -pi: (Cs lam^3 / 2) u^2 + lam df u + 1 = 0, u = k^2 (smaller root)
    a, b = 0.5 * 1.2e7 * lam**3, lam * -1000.0
    assert zs[0] == pytest.approx(math.sqrt((-b - math.sqrt(b * b - 4 * a)) / (2 * a)), rel=1e-6)


def test_airy_probe_fwhm_and_extractor():
    lam = P.wavelength_A(200)
    I = P.probe_intensity(22.0, lam, n=512, pixel_A=0.02)
    fw = ob.fwhm_2d(I, 0.02)
    assert fw == pytest.approx(P.airy_fwhm_A(22.0, lam), rel=0.03)
    assert ob.fwhm_radial(I, 0.02) == pytest.approx(P.airy_fwhm_A(22.0, lam), rel=0.03)


def test_gaussian_fwhm_extractor():
    y, x = np.indices((201, 201)) - 100
    sigma_px = 6.0
    g = np.exp(-(x**2 + y**2) / (2 * sigma_px**2))
    assert ob.fwhm_2d(g, 0.1) == pytest.approx(2.35482 * sigma_px * 0.1, rel=0.03)


def test_ronchigram_flat_radius_closed_form():
    lam = P.wavelength_A(200)
    cs = 1.2e7
    th = (lam / (2 * cs)) ** 0.25 * 1e3
    assert P.ronchigram_flat_radius_mrad(cs, lam) == pytest.approx(th, rel=1e-3)
    r = P.ronchigram_infinite_mag_mrad(cs, -1000.0)
    assert r["azimuthal"] / r["radial"] == pytest.approx(math.sqrt(3))


def test_debye_waller_monotonic_and_magnitude():
    # Au: theta_D ~ 165 K, 197 amu -> B(293 K) ~ 0.6 Å^2 (Peng et al. tabulations: 0.6-0.65)
    B = P.debye_waller_B(293, 165, 196.97)
    assert 0.5 < B < 0.75
    assert P.debye_waller_B(100, 165, 196.97) < B


def test_thon_ring_minima_on_synthetic_ctf():
    tem = SyntheticTEM(n=512)
    cfg = {"defocus_nm": -100, "fov_nm": 25}
    acq = tem.acquire(cfg)
    lam = P.wavelength_A(200)
    theory = P.ctf_zeros(-1000.0, 1.2e7, lam, k_max=0.7)
    meas = ob.thon_ring_minima(acq.image, acq.pixel_A, 0.1, 0.7)
    dk = 1 / (512 * acq.pixel_A)
    for t in theory[:4]:
        assert np.min(np.abs(meas - t)) < 1.5 * dk


def test_envelope_log_ratio_recovers_focal_spread_difference():
    tem = SyntheticTEM(n=512)
    base = {"defocus_nm": -60, "fov_nm": 15, "profile.convTEM": 0.005}
    acq = tem.acquire({**base, "profile.Cc": 3.0})
    ref = tem.acquire({**base, "profile.Cc": 0.5})
    lam = P.wavelength_A(200)
    d1 = P.focal_spread_A(3.0, 0.7, 200, 1e-6, 5e-7)
    d0 = P.focal_spread_A(0.5, 0.7, 200, 1e-6, 5e-7)
    fit = ob.envelope_log_ratio(acq.image, ref.image, acq.pixel_A, 0.15, 0.9,
                                basis_fn=lambda k: (np.pi * lam) ** 2 * k**4)
    assert fit["c1"] == pytest.approx(d1**2 - d0**2, rel=0.05)


def test_bragg_peaks_and_friedel_symmetry():
    n, kpp = 256, 0.01
    a = np.zeros((n, n))
    yy, xx = np.indices(a.shape)
    c = n // 2
    spots = [(0, 0, 100.0)]
    for h in range(-3, 4):
        for k in range(-3, 4):
            if (h, k) != (0, 0):
                spots.append((h * 20, k * 20, 10.0 * math.exp(-0.05 * (h * h + k * k))))
    def render(sp, asym=0.0):
        img = np.full((n, n), 1e-3)
        for dy, dx, I in sp:
            f = 1 + asym if (dy > 0 or (dy == 0 and dx > 0)) else 1.0
            img += I * f * np.exp(-((yy - c - dy) ** 2 + (xx - c - dx) ** 2) / (2 * 1.0**2))
        return img
    pk = ob.bragg_peaks(render(spots), kpp)
    g1 = [p for p in pk if abs(p["k"] - 0.2) < 0.005]
    assert len(g1) == 4
    assert all(p["d"] == pytest.approx(5.0, rel=0.01) for p in g1)
    sym = ob.friedel_pairs(pk, 2 * kpp)
    assert max(abs(q["asymmetry"]) for q in sym) < 1e-6
    asym = ob.friedel_pairs(ob.bragg_peaks(render(spots, asym=0.2), kpp), 2 * kpp)
    assert max(abs(q["asymmetry"]) for q in asym) == pytest.approx(0.2 / 2.2, rel=0.02)


def test_noise_pair_and_highpass_poisson():
    rng = np.random.default_rng(0)
    N = 50.0
    a = rng.poisson(N, (256, 256)) / N
    b = rng.poisson(N, (256, 256)) / N
    st = ob.noise_pair_stats(a, b)
    assert st["N_eff"] == pytest.approx(N, rel=0.03)
    assert not st["identical"]
    assert ob.noise_pair_stats(a, a.copy())["identical"]
    assert ob.noise_highpass_stats(a)["N_eff"] == pytest.approx(N, rel=0.08)


def test_eels_poisson_plural_scattering():
    E = np.arange(-10, 120, 0.05)
    tl, Ep, w = 0.5, 15.0, 1.0
    s = np.exp(-0.5 * (E / 0.3) ** 2)
    for n in range(1, 8):
        s = s + P.poisson_plural_ratio(n, tl) * np.exp(-0.5 * ((E - n * Ep) / (w * math.sqrt(n))) ** 2) / (
            w * math.sqrt(n) / 0.3)
    r = ob.eels_lowloss_ratios(s, E, 3.0, Ep)
    assert r["t_over_lambda"] == pytest.approx(tl, rel=0.01)
    assert r["P1_over_P0"] == pytest.approx(tl, rel=0.02)
    assert r["P2_over_P0"] == pytest.approx(tl**2 / 2, rel=0.05)


def test_gaussian_peak_fit_eds():
    E = np.arange(0, 20000, 10.0)
    fw = P.eds_fwhm_eV(9713, 128)
    sig = fw / 2.35482
    s = 5 + 1000 * np.exp(-0.5 * ((E - 9713) / sig) ** 2)
    r = ob.gaussian_peak_fit(s, E, 9713, 400)
    assert r["fwhm"] == pytest.approx(fw, rel=0.01)
    assert r["center"] == pytest.approx(9713, abs=1)
