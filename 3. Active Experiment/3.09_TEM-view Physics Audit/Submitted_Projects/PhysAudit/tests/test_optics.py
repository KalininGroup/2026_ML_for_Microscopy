"""Known-answer tests for the optics/coherence extractors (synthetic weak-phase images, textbook conventions)."""

import math

import numpy as np
import pytest

from mic3 import physics as P
from mic3.audit import measures_optics as MO
from mic3.instrument import observables as ob
from mic3.instrument.synthetic import SyntheticTEM


def _wpo_image(n, px, kV, df_A, Cs_A, A1_A=0.0, phi_A1_deg=0.0, delta_A=0.0, alpha_rad=0.0, seed=3, w=0.0):
    """Weak phase(+amplitude) object image, chi with two-fold astigmatism df(phi) = df + A1 cos 2(phi - phi_A1).

    phi is CCW from +x with +y = up (decreasing row index), the convention of measures_optics.
    """
    lam = P.wavelength_A(kV)
    k1 = np.fft.fftfreq(n, d=px)
    KY, KX = np.meshgrid(k1, k1, indexing="ij")
    KYup = -KY
    K = np.hypot(KX, KYup)
    PHI = np.arctan2(KYup, KX)
    dfl = df_A + A1_A * np.cos(2 * (PHI - math.radians(phi_A1_deg)))
    chi = np.pi * lam * dfl * K**2 + 0.5 * np.pi * Cs_A * lam**3 * K**4
    env = P.temporal_envelope(K, delta_A, lam) * P.spatial_envelope(K, alpha_rad, df_A, Cs_A, lam)
    obj = np.fft.fft2(np.random.default_rng(seed).standard_normal((n, n)))
    return 1 + np.real(np.fft.ifft2(0.02 * obj * 2 * (np.sin(chi) + w * np.cos(chi)) * env))


def test_nearest_thon_minimum_recovers_known_zero():
    kV, px = 200, 0.6
    img = _wpo_image(256, px, kV, -2000.0, 1.2e7)
    th = P.ctf_zeros(-2000.0, 1.2e7, P.wavelength_A(kV), 0.8 * ob.nyquist_k(px))
    for n in (2, 3, 5):
        r = MO.nearest_thon_minimum(img, px, th[n - 1], 0.05, 0.8 * ob.nyquist_k(px))
        assert r["k"] == pytest.approx(th[n - 1], abs=1 / (256 * px) / 2)
        assert abs(r["k"] - th[n - 1]) < 0.25 * r["local_spacing"]


def test_thon_zero_wrapper_and_amplitude_contrast_sign():
    # w > 0 moves the chi = -pi zero outward for underfocus (sin chi + w cos chi = 0 at chi = -pi - atan w)
    # (and adds an extra very-low-k zero at chi = -atan w, so the chi = -pi zero becomes index 2 instead of 1)
    z0 = MO.thon_zero_k(1, -200, 1.2, 200, 0.0)
    zw = MO.thon_zero_k(2, -200, 1.2, 200, 0.1)
    assert MO.thon_zero_k(1, -200, 1.2, 200, 0.1) < 0.05
    assert z0 < zw < 1.02 * z0
    lam = P.wavelength_A(200)
    assert math.sin(float(P.chi(zw, -2000.0, 1.2e7, lam)) + math.atan(0.1)) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("A1_nm,phi", [(5.0, 30.0), (10.0, 120.0), (3.0, 75.0)])
def test_ring_astigmatism_known_answer(A1_nm, phi):
    kV, px, df = 200, 0.5, -1500.0
    img = _wpo_image(384, px, kV, df, 1.2e7, A1_A=A1_nm * 10, phi_A1_deg=phi)
    r = MO.ring_defocus_vs_azimuth(img, px, P.wavelength_A(kV), 1.2e7, df, 0.12, 0.75, n_sectors=18)
    f = MO.fit_twofold(r["phi_rad"], r["df_A"])
    assert f["A_A"] / 10 == pytest.approx(A1_nm, abs=0.4)
    assert f["df0_A"] == pytest.approx(df, abs=5)
    assert abs(MO.angle_diff_mod180(f["phi0_deg"], phi)) < 4


def test_ring_astigmatism_zero_when_round():
    kV, px, df = 200, 0.5, -1500.0
    img = _wpo_image(384, px, kV, df, 1.2e7)
    r = MO.ring_defocus_vs_azimuth(img, px, P.wavelength_A(kV), 1.2e7, df, 0.12, 0.75)
    assert MO.fit_twofold(r["phi_rad"], r["df_A"])["A_A"] < 3.0  # < 0.3 nm


def test_angle_diff_mod180():
    assert MO.angle_diff_mod180(179, 1) == pytest.approx(-2)
    assert MO.angle_diff_mod180(10, 100) == pytest.approx(90)


def test_alt_focal_spread_is_frel_times_all_terms():
    f = P.relativistic_chromatic_factor(200)
    assert MO.focal_spread_alt_A(1.2, 0.0, 200, 0.0, 5e-6) == pytest.approx(f * P.focal_spread_A(1.2, 0.0, 200, 0, 5e-6))
    # identical when the lens-current term vanishes
    assert MO.focal_spread_alt_A(1.2, 0.7, 200, 1e-6, 0) == pytest.approx(P.focal_spread_A(1.2, 0.7, 200, 1e-6, 0))


def test_scherzer_wrapper():
    lam = P.wavelength_A(200)
    assert MO.scherzer_nm(1.2, 200, 1) == pytest.approx(-1.2 * math.sqrt(1.2e7 * lam) / 10)
    assert MO.scherzer_nm(1.2, 200, 0) == pytest.approx(-math.sqrt(4 / 3 * 1.2e7 * lam) / 10)


def _diff_design(kV, X, b=2e-5):
    """Test (dII = X, dVV = a) vs reference (dII = 0, dVV = b) with equal rms focal spread under textbook physics."""
    f = P.relativistic_chromatic_factor(kV)
    a = math.sqrt(b**2 - 4 * X**2 / f**2)
    return a


@pytest.mark.parametrize("kV", [80, 200, 300])
def test_differential_lens_current_design_on_synthetic_twin(kV):
    """Correct twin: delta^2 difference ~ 0; twin with f_rel on all terms: Cc^2 (f^2 - 1)(2X)^2 (within 15 %)."""
    X, b, Cc = 1e-5, 2e-5, 0.5
    a = _diff_design(kV, X, b)
    base = {"mode": "tem", "kV": kV, "corrector": True, "fov_nm": 10, "defocus_nm": -10, "profile.Cc": Cc,
            "profile.dE": 0.05}
    test = {**base, "profile.dII": X, "profile.dVV": a}
    ref = {**base, "profile.dII": 0.0, "profile.dVV": b}
    lam = P.wavelength_A(kV)
    d_ref = P.focal_spread_A(Cc, 0.05, kV, b, 0)
    k_max = min(0.85, (6 / ((math.pi * lam) ** 2 * d_ref**2)) ** 0.25)
    basis = lambda k: (math.pi * lam) ** 2 * k**4  # noqa: E731
    tem = SyntheticTEM(n=224)
    tem_test, tem_ref = tem.acquire(test), tem.acquire(ref)
    fit = ob.envelope_log_ratio(tem_test.image, tem_ref.image, tem_test.pixel_A, 0.12, k_max, basis_fn=basis)
    f = P.relativistic_chromatic_factor(kV)
    alt = (Cc * 1e7) ** 2 * (f**2 - 1) * (2 * X) ** 2
    assert abs(fit["c1"]) < 0.02 * alt

    # emulate the suspected bug by giving the twin the alt focal spread directly
    d_test_alt = MO.focal_spread_alt_A(Cc, 0.05, kV, a, X)
    d_ref_alt = MO.focal_spread_alt_A(Cc, 0.05, kV, b, 0)
    t2 = SyntheticTEM(n=224, bugs={"frozen_focal_spread": d_test_alt}).acquire(test)
    r2 = SyntheticTEM(n=224, bugs={"frozen_focal_spread": d_ref_alt}).acquire(ref)
    fit2 = ob.envelope_log_ratio(t2.image, r2.image, t2.pixel_A, 0.12, k_max, basis_fn=basis)
    assert fit2["c1"] == pytest.approx(alt, rel=0.15)
