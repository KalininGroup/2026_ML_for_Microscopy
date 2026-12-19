"""Template bank: every theory cascade as the microscope would show it, apart from the unknown axis distortions.

For each grid cascade and each resolution variant (off / easy / medium / hard levels of the challenge's
'warm-broad' family), every filling row A(w, nu) is mixed with the c weight at the tip, smeared in nu,
broadened exactly like the official forward model (thermal, lock-in, Gaussian), put on a fine 0.1 mV grid
and smoothed like the data. A bias shift is then an index offset on the fine grid, so the bank holds every
row at every shift, centred and normalised: one matrix product gives all correlations with a measured map.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from cascade_hunters.io import theory_index, load_theory
from cascade_hunters.forward import broaden

FINE = 0.1      # mV: fine energy grid (bias grids of the data are multiples of it)
SMOOTH = 1.0    # meV: Gaussian smoothing applied to data and templates alike
EMAX = 60.0     # mV: compared energy window |V| <= EMAX

# Nominal values of the challenge's 'warm-broad' family (energy resolution, nu inhomogeneity, c weight at tip)
# at its levels x0 (off), x0.5 (easy), x1 (medium), x2 (hard). Source: cascade_hunters._pseudo_set.FAMILIES.
VARIANTS = [
    dict(name="off",    T_exp=0.0,  V_mod=0.0,   sigma_E=0.0, r_cf=0.0,   sigma_nu=0.0),
    dict(name="easy",   T_exp=1.25, V_mod=0.625, sigma_E=0.5, r_cf=0.075, sigma_nu=0.0125),
    dict(name="medium", T_exp=2.5,  V_mod=1.25,  sigma_E=1.0, r_cf=0.15,  sigma_nu=0.025),
    dict(name="hard",   T_exp=5.0,  V_mod=2.5,   sigma_E=2.0, r_cf=0.3,   sigma_nu=0.05),
]


def smear_nu(L, nu, sigma):
    """Filling inhomogeneity as in the forward model: 7-point Gauss-Hermite average over nearest rows."""
    if sigma <= 0:
        return L
    xs, ws = np.polynomial.hermite_e.hermegauss(7)
    ws = ws / ws.sum()
    out = np.zeros_like(L)
    for x, wt in zip(xs, ws):
        q = np.clip(nu + sigma * x, nu[0], nu[-1])
        idx = np.abs(nu[None, :] - q[:, None]).argmin(1)
        out += wt * L[idx]
    return out


def render_rows(c, variant, u):
    """Rows of cascade c for one variant, on the fine energy grid u (mV), before smoothing."""
    L = c.Af + variant["r_cf"] * c.Ac
    L = smear_nu(L, c.nu, variant["sigma_nu"])
    if variant["T_exp"] > 0 or variant["V_mod"] > 0 or variant["sigma_E"] > 0:
        L = broaden(L, c.w, variant["T_exp"], variant["V_mod"], variant["sigma_E"])
    return np.array([np.interp(u, c.w, row) for row in L])


class Bank:
    """All grid cascades x variants x bias shifts, as centred unit vectors on the compared bias points V."""

    def __init__(self, V, shifts, variants=VARIANTS, names=None, smooth=SMOOTH, cascades=None, verbose=False,
                 extra=None, highpass=None):
        """extra: list of (name, TheoryCascade, (theta, eps, w0w1)) appended after the grid (e.g. CT-QMC cascades).
        highpass: meV; if set, a Gaussian-smoothed copy of that width is subtracted from every spectrum (data alike),
        which removes smooth backgrounds (tip density of states, remote bands) that the theory does not hold."""
        self.highpass = highpass
        self.V = np.round(np.asarray(V, float), 1)
        self.shifts = np.round(np.asarray(shifts, float), 1)
        self.variants = variants
        index = theory_index()
        if names is not None:
            index = [r for r in index if r["name"] in set(names)]
        self.index = index
        self.names = [r["name"] for r in index]
        self.labels = np.array([[r["theta"], r["eps"], r["w0w1"]] for r in index])
        cas = cascades or {}
        self.casc = [cas[n] if n in cas else load_theory(n) for n in self.names]
        self.n_grid = len(self.names)
        for name, c, lab in (extra or []):
            self.names.append(name)
            self.casc.append(c)
            self.labels = np.vstack([self.labels, np.array(lab, float)[None, :]])
        self.nu_rows = [np.asarray(c.nu, float) for c in self.casc]
        sizes = [len(n) for n in self.nu_rows]
        self.row0 = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        self.N = int(self.row0[-1])
        pad = np.abs(self.shifts).max() + 3 * smooth + 1.0
        self.u = np.round(np.arange(self.V.min() - pad, self.V.max() + pad + FINE / 2, FINE), 1)
        base = np.round((self.V - self.u[0]) / FINE).astype(int)
        K, nV = len(self.shifts), len(self.V)
        self.T = {}
        for v in variants:
            R = np.concatenate([render_rows(c, v, self.u) for c in self.casc])
            R = gaussian_filter1d(R, smooth / FINE, axis=1)
            if highpass:
                R = R - gaussian_filter1d(R, highpass / FINE, axis=1)
            Tk = np.empty((K, self.N, nV), np.float32)
            for k, d in enumerate(self.shifts):
                X = R[:, base - int(round(d / FINE))]
                X = X - X.mean(1, keepdims=True)
                X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
                Tk[k] = X
            self.T[v["name"]] = Tk
            if verbose:
                print(f"bank: variant {v['name']} done", flush=True)

    def block(self, ci):
        return slice(int(self.row0[ci]), int(self.row0[ci + 1]))

    def template(self, ci, variant, rows, shifts_mV):
        """Normalised template columns (nV, J) for cascade ci: row index and bias shift per column."""
        Tk = self.T[variant]
        sl = self.block(ci)
        k = np.clip(np.round((np.asarray(shifts_mV) - self.shifts[0]) / (self.shifts[1] - self.shifts[0])).astype(int),
                    0, len(self.shifts) - 1)
        return np.stack([Tk[kk, sl.start + r] if r >= 0 else np.zeros(len(self.V), np.float32)
                         for r, kk in zip(rows, k)], 1)
