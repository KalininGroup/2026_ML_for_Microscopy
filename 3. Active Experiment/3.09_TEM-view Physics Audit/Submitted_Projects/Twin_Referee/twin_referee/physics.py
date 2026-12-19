"""The physics the referee trusts: textbook formulas and two saved reference calculations. Nothing here reads the twin."""
from pathlib import Path
import numpy as np

H, M0, Q, C = 6.62607015e-34, 9.1093837e-31, 1.602176634e-19, 2.99792458e8
MC2 = 510.99895                      # electron rest energy, keV
DATA = Path(__file__).with_name("data")


def wavelength(kV):
    """Relativistic electron wavelength, in angstrom."""
    v = kV * 1e3
    return 1e10 * H / np.sqrt(2 * M0 * Q * v * (1 + Q * v / (2 * M0 * C**2)))


def beta2(kV):
    """(v/c)^2 of the beam electrons."""
    return 1 - 1 / (1 + kV / MC2) ** 2


def u2(T, theta=200.0, u2_room=0.0064):
    """Mean-square thermal vibration (A^2): Einstein model with TEM-view's documented values (200 K, 0.08 A rms at 293 K)."""
    return u2_room * np.tanh(theta / (2 * 293.0)) / np.tanh(theta / (2 * np.asarray(T, float)))


def debye_waller(g, T0, T1):
    """Intensity of a spot at g (1/A) after heating from T0 to T1, single scattering."""
    return np.exp(-4 * np.pi**2 * (u2(T1) - u2(T0)) * np.asarray(g, float) ** 2)


def focal_spread(kV, Cc_mm, dE_eV, dVV=1e-6, dII=5e-7):
    """Focal spread (standard deviation, A) from Cc, the energy spread (FWHM) and the supply stabilities (rms)."""
    E = kV * 1e3
    rel = (1 + kV / MC2) / (1 + kV / (2 * MC2))
    return Cc_mm * 1e7 * rel * np.sqrt((dE_eV / 2.3548 / E) ** 2 + dVV**2 + 4 * dII**2)


def knock_on_barn(kV, Ed_eV=21.14, Z=6, A=12.011):
    """McKinley-Feshbach cross-section (barn) for knocking out an atom at rest. Ed for graphene: Susi et al. 2016, Fig. 2."""
    mc2, E = MC2 * 1e3, kV * 1e3
    Tmax = 2 * E * (E + 2 * mc2) / (A * 931.49410e6)
    if Tmax <= Ed_eV:
        return 0.0
    b2 = beta2(kV)
    b, a, r = np.sqrt(b2), Z / 137.036, Tmax / Ed_eV
    s = 4 * Z**2 * 13.6057**2 / mc2**2 * np.pi * 0.529177e-8**2 * (1 - b2) / b2**2
    return float(1e24 * s * (r - 1 - b2 * np.log(r) + np.pi * a * b * (2 * (np.sqrt(r) - 1) - np.log(r))))


def malis_mfp(kV, Z, beta_mrad):
    """Inelastic mean free path (nm), parameterisation of Malis, Cheng and Egerton 1988 (stated accuracy 20 %)."""
    F = (1 + kV / 1022) / (1 + kV / 511) ** 2
    Em = 7.6 * Z**0.36
    return 106 * F * (kV / Em) / np.log(2 * beta_mrad * kV / Em)


def probe(kV, alpha_mrad, df_A, Cs_A, spread_A, n=256, dx=0.1, nodes=21):
    """STEM probe intensity (sum 1), averaged over a Gaussian spread of focus."""
    lam = wavelength(kV)
    k = np.fft.fftfreq(n, dx)
    k2 = k[:, None] ** 2 + k[None, :] ** 2
    A = k2 <= (alpha_mrad * 1e-3 / lam) ** 2
    out = np.zeros((n, n))
    q = np.linspace(-2.5, 2.5, nodes)
    for x, w in zip(q, np.exp(-0.5 * q**2)):
        chi = np.pi * lam * (df_A + x * spread_A) * k2 + 0.5 * np.pi * Cs_A * lam**3 * k2**2
        out += w * np.abs(np.fft.ifft2(A * np.exp(-1j * chi))) ** 2
    return out / out.sum()


def lattice_contrast(p, g, dx=0.1):
    """How strongly a probe (intensity on a dx grid, centred at index 0) transfers a lattice period 1/g: 1 perfect, 0 none."""
    n = p.shape[0]
    x = np.fft.fftfreq(n, 1 / n) * dx
    return float(abs((p * np.exp(-2j * np.pi * g * x)[None, :]).sum()))


def haadf_reference(t_nm):
    """Fraction of the beam on a 66-200 mrad detector for SrTiO3 [001], 200 kV, 22 mrad: frozen-phonon multislice (abTEM)."""
    d = np.loadtxt(DATA / "haadf_thickness_abtem.csv", delimiter=",", skiprows=1)
    return np.interp(t_nm, d[:, 0], d[:, 1])


def heating_reference():
    """Thickness (nm) and hot/cold intensity of the inner SrTiO3 spots, 293 to 1009 K: frozen-phonon multislice (abTEM)."""
    return np.loadtxt(DATA / "heating_abtem.csv", delimiter=",", skiprows=1).T
