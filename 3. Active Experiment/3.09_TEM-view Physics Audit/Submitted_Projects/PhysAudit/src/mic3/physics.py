"""Independent analytical electron-optics and spectroscopy theory used to pre-register predictions.

Written from textbook/literature equations only (Kirkland 2010 *Advanced Computing in EM*; Reimer & Kohl
*TEM*; Williams & Carter; Egerton *EELS in the EM*; Frank 1973 Optik 38:519; Fiori & Newbury 1978), never from
TEM-view's sources. Every convention that differs between references is an explicit argument:

* lengths in Å, spatial frequency k in 1/Å, angles in rad unless the name says mrad;
* defocus ``df_A`` < 0 is underfocus, aberration function chi(k) = pi*lam*df*k^2 + pi/2*Cs*lam^3*k^4;
* focal spread ``delta_A`` is the **rms** (1-sigma) defocus spread: E_t = exp(-1/2 (pi lam delta)^2 k^4).
  abTEM's ``focal_spread`` uses E_t = exp(-(1/2 pi lam delta')^2 k^4), i.e. delta' = sqrt(2) * delta;
* illumination semi-angle ``alpha`` is the 1/e half-width of a Gaussian angular distribution
  exp(-theta^2/alpha^2): E_s = exp(-(pi alpha / lam)^2 (df lam k + Cs lam^3 k^3)^2).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate, optimize

H = 6.62607015e-34
M0 = 9.1093837015e-31
E_CHARGE = 1.602176634e-19
C_LIGHT = 2.99792458e8
KB = 1.380649e-23
AMU = 1.66053906660e-27
M0C2_EV = M0 * C_LIGHT**2 / E_CHARGE  # 510998.95 eV
FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))  # 2.3548


# ---------------------------------------------------------------------------------------------------------
# Beam
# ---------------------------------------------------------------------------------------------------------
def wavelength_A(kV: float) -> float:
    """Relativistic electron wavelength (Å)."""
    V = kV * 1e3
    p = math.sqrt(2 * M0 * E_CHARGE * V * (1 + E_CHARGE * V / (2 * M0 * C_LIGHT**2)))
    return H / p * 1e10


def relativistic_chromatic_factor(kV: float) -> float:
    """(1 + eU/m0c^2) / (1 + eU/2m0c^2): converts dE/E into the relativistic focal change (Reimer & Kohl)."""
    eps = kV * 1e3 / M0C2_EV
    return (1 + eps) / (1 + eps / 2)


def interaction_parameter(kV: float) -> float:
    """sigma (rad / (V Å)) — Kirkland eq. 5.6."""
    lam = wavelength_A(kV)
    V = kV * 1e3
    return 2 * math.pi / (lam * V) * (M0C2_EV + V) / (2 * M0C2_EV + V)


# ---------------------------------------------------------------------------------------------------------
# Coherent transfer
# ---------------------------------------------------------------------------------------------------------
def chi(k, df_A: float, Cs_A: float, lam_A: float, C5_A: float = 0.0):
    k = np.asarray(k, dtype=float)
    return (np.pi * lam_A * df_A * k**2 + 0.5 * np.pi * Cs_A * lam_A**3 * k**4
            + (np.pi / 3) * C5_A * lam_A**5 * k**6)


def ctf_zeros(df_A: float, Cs_A: float, lam_A: float, k_max: float, amp_contrast: float = 0.0,
              n_max: int = 50) -> np.ndarray:
    """Spatial frequencies (1/Å) of the zeros of |sin(chi) + w cos(chi)| for 0 < k <= k_max, ascending."""
    phase = math.atan(amp_contrast)
    k = np.linspace(1e-4, k_max, 200_000)
    g = np.sin(chi(k, df_A, Cs_A, lam_A) + phase)
    idx = np.nonzero(np.sign(g[1:]) != np.sign(g[:-1]))[0]
    f = lambda x: math.sin(float(chi(x, df_A, Cs_A, lam_A)) + phase)  # noqa: E731
    return np.array([optimize.brentq(f, k[i], k[i + 1]) for i in idx[:n_max]])


def ctf_zero_k(n: int, df_A: float, Cs_A: float, kV: float, amp_contrast: float = 0.0) -> float:
    """k (1/Å) of the n-th (1-based) CTF zero."""
    zs = ctf_zeros(df_A, Cs_A, wavelength_A(kV), k_max=2.0, amp_contrast=amp_contrast, n_max=n)
    return float(zs[n - 1]) if len(zs) >= n else float("nan")


def scherzer_defocus_A(Cs_A: float, lam_A: float, extended: bool = False) -> float:
    """Scherzer defocus (Å, negative = underfocus): -sqrt(4/3 Cs lam), or -1.2 sqrt(Cs lam) if extended."""
    return -(1.2 if extended else math.sqrt(4 / 3)) * math.sqrt(Cs_A * lam_A)


# ---------------------------------------------------------------------------------------------------------
# Partial coherence
# ---------------------------------------------------------------------------------------------------------
def focal_spread_A(Cc_mm: float, dE_eV: float, kV: float, dV_over_V: float = 0.0, dI_over_I: float = 0.0,
                   dE_is_fwhm: bool = True, relativistic: bool = True) -> float:
    """rms focal spread (Å): Cc * sqrt((sigma_E/E)^2 + (sigma_V/V)^2 + (2 sigma_I/I)^2).

    ``relativistic`` multiplies the energy and HT terms by (1+eps)/(1+eps/2) (Reimer & Kohl); Kirkland 2010
    eq. 3.42 omits it. The lens-current term is never multiplied (the focal length depends on I^2 directly).
    """
    sigma_E = dE_eV / FWHM_PER_SIGMA if dE_is_fwhm else dE_eV
    f = relativistic_chromatic_factor(kV) if relativistic else 1.0
    E = kV * 1e3
    return Cc_mm * 1e7 * math.sqrt((f * sigma_E / E) ** 2 + (f * dV_over_V) ** 2 + (2 * dI_over_I) ** 2)


def temporal_envelope(k, delta_A: float, lam_A: float):
    k = np.asarray(k, dtype=float)
    return np.exp(-0.5 * (np.pi * lam_A * delta_A) ** 2 * k**4)


def spatial_envelope(k, alpha_rad: float, df_A: float, Cs_A: float, lam_A: float):
    k = np.asarray(k, dtype=float)
    return np.exp(-((np.pi * alpha_rad / lam_A) ** 2) * (df_A * lam_A * k + Cs_A * lam_A**3 * k**3) ** 2)


def information_limit_A(delta_A: float, lam_A: float) -> float:
    """k where E_t = exp(-2): d = sqrt(pi lam delta / 2)."""
    return math.sqrt(math.pi * lam_A * delta_A / 2)


# ---------------------------------------------------------------------------------------------------------
# Probe and Ronchigram
# ---------------------------------------------------------------------------------------------------------
def airy_fwhm_A(alpha_mrad: float, lam_A: float) -> float:
    """FWHM of the aberration-free probe intensity |2 J1(v)/v|^2: 0.5145 lam / alpha."""
    return 0.51447 * lam_A / (alpha_mrad * 1e-3)


def probe_intensity(alpha_mrad: float, lam_A: float, df_A: float = 0.0, Cs_A: float = 0.0,
                    n: int = 512, pixel_A: float = 0.05) -> np.ndarray:
    """Coherent probe intensity on an n x n grid (sum normalised to 1) from the aperture and chi(k)."""
    kx = np.fft.fftfreq(n, d=pixel_A)
    K = np.hypot(*np.meshgrid(kx, kx, indexing="ij"))
    A = (K * lam_A <= alpha_mrad * 1e-3).astype(float)
    psi = np.fft.fftshift(np.fft.ifft2(A * np.exp(-1j * chi(K, df_A, Cs_A, lam_A))))
    inten = np.abs(psi) ** 2
    return inten / inten.sum()


def ronchigram_flat_radius_mrad(Cs_A: float, lam_A: float, df_A: float = 0.0, tol_rad: float = math.pi / 4) -> float:
    """Largest theta with |chi(theta)| <= tol for chi(theta) = 2pi/lam (df theta^2/2 + Cs theta^4/4).

    The quarter-wave (pi/4) Rayleigh criterion of Lupini/Krivanek. For df = 0: theta = (lam / 2 Cs)^(1/4).
    """
    th = np.linspace(1e-6, 0.3, 300_000)
    c = 2 * np.pi / lam_A * (0.5 * df_A * th**2 + 0.25 * Cs_A * th**4)
    bad = np.nonzero(np.abs(c) > tol_rad)[0]
    return float(th[bad[0]] * 1e3) if len(bad) else float("nan")


def ronchigram_infinite_mag_mrad(Cs_A: float, df_A: float) -> dict[str, float]:
    """Radii of the radial (df + 3 Cs th^2 = 0) and azimuthal (df + Cs th^2 = 0) infinite-magnification rings."""
    if Cs_A == 0 or df_A / Cs_A >= 0:
        return {"radial": float("nan"), "azimuthal": float("nan")}
    return {"radial": math.sqrt(-df_A / (3 * Cs_A)) * 1e3, "azimuthal": math.sqrt(-df_A / Cs_A) * 1e3}


# ---------------------------------------------------------------------------------------------------------
# Diffraction / contrast
# ---------------------------------------------------------------------------------------------------------
def debye_waller_B(T_K: float, theta_D_K: float, mass_amu: float) -> float:
    """Debye-model B = 8 pi^2 <u_x^2> (Å^2) including zero-point motion."""
    x = theta_D_K / T_K
    phi = integrate.quad(lambda t: t / math.expm1(t) if t > 0 else 1.0, 0, x)[0] / x
    B_m2 = 6 * H**2 / (mass_amu * AMU * KB * theta_D_K) * (phi / x + 0.25)
    return B_m2 * 1e20


def debye_waller_ratio(g_invA: float, B1: float, B0: float) -> float:
    """I(g; B1) / I(g; B0) for kinematical intensities I ~ exp(-B g^2 / 2) (g = 1/d)."""
    return math.exp(-(B1 - B0) * g_invA**2 / 2)


def haadf_power_law(Z, n: float = 1.7, I0: float = 1.0):
    return I0 * np.asarray(Z, dtype=float) ** n


def fcc_g(a_A: float, hkl) -> float:
    h, k, l = hkl
    return math.sqrt(h * h + k * k + l * l) / a_A


# ---------------------------------------------------------------------------------------------------------
# Spectroscopy & counting statistics
# ---------------------------------------------------------------------------------------------------------
def poisson_plural_ratio(n: int, t_over_lambda: float) -> float:
    """P_n / P_0 = (t/lambda)^n / n! for independent inelastic events (Egerton)."""
    return t_over_lambda**n / math.factorial(n)


def log_ratio_t_over_lambda(I_total: float, I_zlp: float) -> float:
    return math.log(I_total / I_zlp)


def eds_fwhm_eV(E_eV: float, fwhm_mn_eV: float, E_mn_eV: float = 5895.0, coeff: float = 2.5) -> float:
    """Fiori & Newbury: FWHM(E)^2 = FWHM(Mn Ka)^2 + 2.5 (E - E_MnKa)  [eV]."""
    return math.sqrt(fwhm_mn_eV**2 + coeff * (E_eV - E_mn_eV))


def shot_noise_snr(electrons: float) -> float:
    return math.sqrt(electrons)


def electrons_per_pixel(dose_e_per_A2: float, pixel_A: float) -> float:
    return dose_e_per_A2 * pixel_A**2
