"""McKinley-Feshbach knock-on cross-section, optionally averaged over the target's thermal out-of-plane velocity
(Meyer et al. PRL 108, 196102 (2012) approach: E_max depends on the atom's velocity along the beam)."""
import numpy as np
ME = 510998.95; AMU = 931.494e6; A0 = 0.529177e-8; ER = 13.6057; ALPHA = 1 / 137.036  # eV, cm
def beta(E): g = 1 + E / ME; return np.sqrt(1 - 1 / g ** 2)
def emax(E, M, v=0.0):
    """Max transfer to nucleus of mass M (amu) moving with velocity v (m/s) along the beam (Meyer 2012, Eq. 1 non-rel. target)."""
    Mc2 = M * AMU; c = 2.99792458e8; p = np.sqrt(E * (E + 2 * ME))  # eV/c, electron momentum
    # head-on: nucleus momentum change 2(p + M v)?? use exact 1D elastic relativistic-electron/nonrel-nucleus: T = (2 p c + M v c)^2 / (2 Mc2) - M v^2/2
    pv = Mc2 * v / c
    return ((2 * p + pv) ** 2 - pv ** 2) / (2 * Mc2)
def sigma_mf(E, Z, M, Ed, v=0.0):
    """MF cross-section in barn for threshold Ed (eV), electron energy E (eV)."""
    Tm = emax(E, M, v); b = beta(E)
    if np.ndim(Tm) == 0 and Tm <= Ed: return 0.0
    x = np.maximum(Tm / Ed, 1.0)
    s = 4 * np.pi * A0 ** 2 * Z ** 2 * ER ** 2 / ME ** 2 * (1 - b ** 2) / b ** 4 * (
        (x - 1) - b ** 2 * np.log(x) + np.pi * ALPHA * Z * b * (2 * np.sqrt(x) - np.log(x) - 2))
    return np.where(Tm > Ed, s, 0.0) / 1e-24
def sigma_thermal(E, Z, M, Ed, vrms):
    v = np.linspace(-5, 5, 401) * vrms; w = np.exp(-0.5 * (v / vrms) ** 2); w /= w.sum()
    return float(np.sum(w * sigma_mf(E, Z, M, Ed, v)))
def sigma_dir(E, Z, M, Ed_fn, v=0.0, nT=800, nphi=72):
    """Cross-section (barn) for a direction-dependent threshold Ed_fn(theta_deg, phi_deg) -> eV.
    Recoil at polar angle theta from the beam gets T = T_max cos^2(theta); the recoil azimuth phi is uniform.
    Bin weights are differences of the integrated MF cross-section, so an isotropic Ed reproduces sigma_mf to one bin."""
    Tm = float(emax(E, M, v)); Te = np.linspace(1.0, Tm, nT + 1); Tc = 0.5 * (Te[1:] + Te[:-1])
    s = np.array([float(sigma_mf(E, Z, M, t, v)) if t < Tm else 0.0 for t in Te]); w = s[:-1] - s[1:]
    th = np.degrees(np.arccos(np.sqrt(Tc / Tm))); ph = (np.arange(nphi) + 0.5) * 360 / nphi
    act = np.array([[t > Ed_fn(a, p) for p in ph] for t, a in zip(Tc, th)]).mean(1)  # fraction of azimuths that displace
    return float(np.sum(w * act))
def sigma_dir_thermal(E, Z, M, Ed_fn, vrms, nv=41):
    v = np.linspace(-4, 4, nv) * vrms; w = np.exp(-0.5 * (v / vrms) ** 2); w /= w.sum()
    return float(sum(wi * sigma_dir(E, Z, M, Ed_fn, vi) for wi, vi in zip(w, v)))
if __name__ == "__main__":
    print("E_max(100 kV): C %.2f eV, Si %.2f eV" % (emax(1e5, 12.011), emax(1e5, 28.086)))
    kB = 8.617e-5; vrms = np.sqrt(kB * 300 * 1.602e-19 / (12.011 * 1.6605e-27))
    for Ed in [12, 14, 15, 16, 17, 18, 19, 20, 21.14]:
        print(f"Ed {Ed:5.2f}  sigma static {float(sigma_mf(1e5, 6, 12.011, Ed)):8.3f} b   thermal(classical 300 K) {sigma_thermal(1e5, 6, 12.011, Ed, vrms):8.3f} b")
