"""Fast, vectorised re-implementation of the noiseless part of the public forward model.

The official generator (cascade_hunters._pseudoexp.make_pseudo) maps a theory cascade A(w, nu) to an STM map:
  nu_j = gate_to_nu(gate_j; V_cnp, dV_per_nu, c_nl)               (gate calibration, possibly non-linear)
  L_j(w) = sum_q h_q [Af + r_cf Ac](nearest theory nu to nu_j + sigma_nu x_q)   (7-point Gauss-Hermite)
  Lb = L (*) thermal(T) (*) lock-in(V_mod) (*) gauss(sigma_E)       (energy resolution)
  g_j(V) = tau(V) Lb_j(V - dE0 - gamma_tip nu_j)                   (bias offset, tip gating, background)
followed by a per-column setpoint normalisation, column jitter and noise.

Here every column is rendered up to an unknown positive per-column scale (which absorbs the setpoint
normalisation, jitter and tip glitches); the smooth background tau(V) is fitted separately (see fit.py).
"""
import numpy as np
from scipy.signal import fftconvolve
import cascade_hunters as ch
from cascade_hunters._pseudoexp import _kernel, KB

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(7)
GH_W = GH_W / GH_W.sum()
NU_LO, NU_HI, NU_RES = -4.3, 4.3, 0.001


def kernel_on(dw, T_exp, V_mod, sigma_E):
    """Combined resolution kernel, identical in construction to _pseudoexp.broaden."""
    half = int(np.ceil(max(10 * KB * T_exp, V_mod, 5 * sigma_E, 2 * dw) / dw))
    x = np.arange(-half, half + 1) * dw
    k = _kernel(x, "thermal", KB * T_exp)
    k = np.convolve(k, _kernel(x, "lockin", V_mod), mode="same")
    k = np.convolve(k, _kernel(x, "gauss", sigma_E), mode="same")
    return k / k.sum()


def gate_to_nu(gate, V_cnp, dV, c_nl):
    gate = np.asarray(gate, float)
    if abs(c_nl) < 1e-12:
        return (gate - V_cnp) / dV
    a, b, c = c_nl, dV, V_cnp - gate
    return (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)


class Cascade:
    """One theory cascade, windowed in energy, with broadened copies for a set of resolution kernels."""

    def __init__(self, name, kernels, wmax=95.0):
        th = ch.load_theory(name)
        self.name = name
        self.nu = np.asarray(th.nu, float)
        sel = np.abs(th.w) <= wmax + 40          # broaden on a wider window, then crop (no edge artefacts)
        w = th.w[sel]
        self.dw = float(w[1] - w[0])
        crop = np.abs(w) <= wmax
        self.w = w[crop]
        self.w0 = float(self.w[0])
        Af, Ac = th.Af[:, sel], th.Ac[:, sel]
        self.Af, self.Ac = {}, {}
        for kname, (T, Vm, sE) in kernels.items():
            k = kernel_on(self.dw, T, Vm, sE)
            self.Af[kname] = fftconvolve(Af, k[None, :], mode="same", axes=1)[:, crop].astype(np.float32)
            self.Ac[kname] = fftconvolve(Ac, k[None, :], mode="same", axes=1)[:, crop].astype(np.float32)


    def nearest(self, nu):
        """Exact nearest theory point (ties -> lower index, as np.argmin in the generator)."""
        x = np.clip(nu, self.nu[0], self.nu[-1])
        hi = np.clip(np.searchsorted(self.nu, x), 1, len(self.nu) - 1)
        lo = hi - 1
        return np.where(np.abs(self.nu[hi] - x) < np.abs(x - self.nu[lo]), hi, lo)

    def rows(self, nu_cols, kname, r_cf=0.0, sigma_nu=0.0):
        """(n_col, n_w) spectra at the theory energy grid for the given column fillings."""
        L = self.Af[kname] if r_cf == 0 else self.Af[kname] + np.float32(r_cf) * self.Ac[kname]
        if sigma_nu > 0:
            ii = self.nearest(nu_cols[:, None] + sigma_nu * GH_X[None, :])        # (ncol, 7)
            return np.einsum("q,cqw->cw", GH_W.astype(np.float32), L[ii])
        return L[self.nearest(nu_cols)]

    def render(self, bias, nu_cols, kname, r_cf=0.0, sigma_nu=0.0, dE0=0.0, gamma=0.0):
        """(n_bias, n_col) noiseless map up to per-column scale and background."""
        rows = self.rows(nu_cols, kname, r_cf, sigma_nu)
        shift = dE0 + gamma * nu_cols                                # evaluate at V - shift
        pos = ((bias[None, :] - shift[:, None]) - self.w0) / self.dw
        i0 = np.clip(np.floor(pos).astype(int), 0, rows.shape[1] - 2)
        f = np.clip(pos - i0, 0.0, 1.0).astype(np.float32)
        r = np.arange(rows.shape[0])[:, None]
        out = rows[r, i0] * (1 - f) + rows[r, i0 + 1] * f
        return out.T                                                 # (n_bias, n_col)


def level_kernels(level_scale, mags=(0.7, 1.0, 1.3)):
    """Resolution kernels for one level: 'none' plus the energy-resolution family at given magnitudes."""
    K = {"none": (0.0, 0.0, 0.0)}
    for m in mags:
        s = level_scale * m
        K[f"res{m:.2f}"] = (2.5 * s, 1.25 * s, 1.0 * s)
    return K
