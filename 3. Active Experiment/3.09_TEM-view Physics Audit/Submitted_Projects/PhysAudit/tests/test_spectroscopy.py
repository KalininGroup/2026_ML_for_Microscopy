"""Known-answer tests for the spectroscopy extractors (synthetic Poisson EELS spectra, Gaussian EDS lines)."""

import math

import numpy as np
import pytest

from mic3.audit import measures_spectroscopy as S


def drude_ssd(e, Ep=16.7, dEp=4.0, tail_r=3.0):
    """Unit-area single-scattering shape: Drude loss function x 1/E (angular integration) + power-law tail."""
    x = np.maximum(e, 1e-6)
    dr = x * dEp * Ep**2 / ((x**2 - Ep**2) ** 2 + (x * dEp) ** 2) / x
    tail = np.where(x > Ep, 0.02 * (x / Ep) ** (-tail_r), 0.0)
    f = np.where(e > 3.0, dr + tail, 0.0)
    return f / f.sum()


def synth_lowloss(tl, start=-5.0, d=0.25, n=2048, fwhm=0.7, Itot=1e7, double_scale=1.0, ssd=drude_ssd):
    """Exact discrete Poisson low-loss spectrum: ZLP (Gaussian) * sum_n e^-tl tl^n/n! S^(*n).

    ``double_scale`` multiplies the n=2 term only (an injected plural-scattering bug)."""
    N = 8 * n
    e = d * np.arange(N)
    Sp = ssd(e)
    Sf = np.fft.rfft(Sp)
    if double_scale == 1.0:
        Pf = np.exp(tl * (Sf - 1))
    else:
        Pf = sum(math.exp(-tl) * tl**k / math.factorial(k) * Sf**k * (double_scale if k == 2 else 1.0)
                 for k in range(12))
    x = start + d * np.arange(N)
    # ZLP sampled on the x-grid, wrapped so that circular convolution places it correctly
    sig = fwhm / S.FWHM_PER_SIGMA
    g = np.exp(-0.5 * (x / sig) ** 2)
    g /= g.sum()
    spec = np.fft.irfft(np.fft.rfft(g) * Pf, N) * Itot
    E = x[:n]
    return E, np.clip(spec[:n], 0, None), Itot * math.exp(-tl)


@pytest.mark.parametrize("tl", [0.1, 0.4, 1.0, 2.0])
def test_logratio_recovers_poisson_t_over_lambda(tl):
    E, s, I0 = synth_lowloss(tl)
    r = S.eels_logratio(s, E)
    truth_trunc = math.log(s.sum() / I0)  # what a perfect I0 would give over this energy range
    assert r["I0_mirror"] / (E[1] - E[0]) == pytest.approx(I0, rel=2e-3)  # integrals are counts x eV
    assert r["t_over_lambda"] == pytest.approx(truth_trunc, rel=5e-3)
    assert r["t_over_lambda"] == pytest.approx(tl, rel=0.02)  # range -5..507 eV keeps >98 % of the losses


def test_logratio_fine_dispersion_and_offset_center():
    E, s, I0 = synth_lowloss(0.5, start=-5.013, d=0.05)
    r = S.eels_logratio(s, E)
    assert r["zlp_center_eV"] == pytest.approx(0.0, abs=0.005)
    assert r["I0_mirror"] / (E[1] - E[0]) == pytest.approx(I0, rel=2e-3)  # integrals are counts x eV


def test_fourier_log_window_ratio_scales_with_thickness():
    tl1, tl0 = 1.2, 0.3
    out = {}
    for tl in (tl1, tl0):
        E, s, _ = synth_lowloss(tl)
        f = S.fourier_log_ssd(s, E, 1.0)
        out[tl] = {w: S.window_sum(f["E"], f["ssd"], *w) / f["I0"] for w in ((8, 25), (28, 45), (45, 80))}
    for w in out[tl0]:
        assert out[tl1][w] / out[tl0][w] == pytest.approx(tl1 / tl0, rel=0.02), w
    # an injected plural-scattering error (double-scattering weight x0.5) is detected in the 28-45 eV window
    E, s, _ = synth_lowloss(tl1, double_scale=0.5)
    f = S.fourier_log_ssd(s, E, 1.0)
    bad = (S.window_sum(f["E"], f["ssd"], 28, 45) / f["I0"]) / out[tl0][(28, 45)]
    assert abs(bad / (tl1 / tl0) - 1) > 0.15


@pytest.mark.parametrize("d,tol", [(0.01, 0.005), (0.05, 0.01), (0.25, 0.05)])
def test_half_max_fwhm_gaussian(d, tol):
    E = -5 + d * np.arange(2048) + 0.37 * d
    s = np.exp(-0.5 * (E / (0.7 / S.FWHM_PER_SIGMA)) ** 2)
    assert S.half_max_fwhm(s, E) == pytest.approx(0.7, rel=tol)


def test_power_law_and_edge_onset():
    E = 200 + 0.25 * np.arange(2048)
    bg = 1e9 * E**-3.2
    sig = 0.5 * bg[np.searchsorted(E, 284.0)] * np.where(E >= 284.0, (E / 284.0) ** -2.0, 0.0)  # sawtooth K edge
    k = np.exp(-0.5 * (np.arange(-20, 21) * 0.25 / (0.7 / S.FWHM_PER_SIGMA)) ** 2)
    s = bg + np.convolve(sig, k / k.sum(), mode="same")
    assert S.power_law_fit(s, E, 220, 275)["r"] == pytest.approx(3.2, abs=0.01)
    r = S.edge_onset_eV(s, E, 230, 280, 320)
    assert r["onset_eV"] == pytest.approx(284.0, abs=0.6)
    assert r["jump_ratio"] == pytest.approx(1.5, rel=0.05)


def test_gaussian_fit_and_area_ratio():
    rng = np.random.default_rng(1)
    E = 10.0 * np.arange(2000)
    lam = 20 + 4000 * np.exp(-0.5 * ((E - 4511) / (130 / S.FWHM_PER_SIGMA)) ** 2) \
        + 520 * np.exp(-0.5 * ((E - 4932) / (135 / S.FWHM_PER_SIGMA)) ** 2)
    s = rng.poisson(lam).astype(float)
    a = S.gaussian_fit(s, E, 4511, 200)
    b = S.gaussian_fit(s, E, 4932, 200)
    assert a["center"] == pytest.approx(4511, abs=2)
    assert a["fwhm"] == pytest.approx(130, rel=0.03)
    assert b["area"] / a["area"] == pytest.approx(520 * 135 / (4000 * 130), rel=0.05)


def test_mean_free_path_formulas():
    # hand calculation: Si (Z=14), 200 kV, beta = 20 mrad -> Em = 19.65 eV, F = 0.6176 -> 110.9 nm
    assert S.malis_lambda_nm(200, 20, 14) == pytest.approx(110.9, rel=0.005)
    assert S.malis_zeff(14, 1 / 3, 8, 2 / 3) == pytest.approx(10.23, abs=0.02)
    lam = S.iakoubovskii_lambda_nm(200, 0.0, 20, 2.33)
    assert 140 < lam < 175  # measured Si ~ 150-165 nm at 200 kV (Oh-Ishi & Ohsuna 2020)
    assert S.iakoubovskii_lambda_nm(200, 0.0, 200, 2.33) > S.iakoubovskii_lambda_nm(200, 0.0, 100, 2.33) * 0.98
