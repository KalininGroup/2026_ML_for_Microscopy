"""Physics-based identification: fit every grid cascade through the public forward model with instrument nuisances.

Key trick (exact for sigma_nu = 0): with a free positive scale per gate column, the misfit of column j against theory
point i is a closed-form number C[j, i]. A gate calibration (V_cnp, dV_per_nu, c_nl) only decides which theory point
each column sees, so its chi^2 is sum_j C[j, idx_j], a table lookup. Thousands of gate maps cost almost nothing.
Shifts dE0 + gamma*nu are applied per theory point (|nu_col - nu_theory| <= 0.05, error <= 0.07 meV).

Nuisance priors follow the public generator design (cascade_hunters._pseudo_set): the difficulty level is given in
meta.json, each distortion family is either off or has magnitude level x nominal x U(0.7, 1.3) with a random sign,
and the four profiles switch disjoint groups of families on. No information about the cascade enters the prior.
"""
import itertools
from numba import njit
import numpy as np
from scipy.ndimage import gaussian_filter1d
import cascade_hunters as ch
from .render import Cascade, gate_to_nu, level_kernels

LEVEL_SCALE = {"easy": 0.5, "medium": 1.0, "hard": 2.0}
DV = 9.5
MAGS = (0.7, 0.85, 1.0, 1.15, 1.3)
SHIFT_MAGS = (0.7, 1.0, 1.3)
PROFILES = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")


# ----------------------------------------------------------------------------- data preparation
def prepare(didv, bias, a=0.04, b=0.015):
    """Inverse-variance-like weights for a map with relative white noise plus a floor (generator noise model)."""
    X = np.asarray(didv, float)
    med = np.nanmedian(np.abs(X))
    Xs = gaussian_filter1d(np.abs(X), 1.5, axis=0)
    W = 1.0 / (a * Xs + b * med) ** 2
    W = W / W.mean()
    return X / med, W


def bg_basis(bias, order=3):
    v = bias / 75.0
    return np.stack([v ** k for k in range(1, order + 1)], 0)       # (order, nb)


# ----------------------------------------------------------------------------- tables
def theory_on_bias(c, bias, kname, r_cf=0.0, dE0=0.0, gamma=0.0, sigma_nu=0.0):
    """(n_theory, n_bias): each theory filling rendered at V - dE0 - gamma*nu (optionally nu-smeared)."""
    rows = c.rows(c.nu, kname, r_cf, sigma_nu)
    shift = dE0 + gamma * c.nu
    pos = ((bias[None, :] - shift[:, None]) - c.w0) / c.dw
    i0 = np.clip(np.floor(pos).astype(int), 0, rows.shape[1] - 2)
    f = np.clip(pos - i0, 0.0, 1.0)
    r = np.arange(rows.shape[0])[:, None]
    return rows[r, i0] * (1 - f) + rows[r, i0 + 1] * f


def table(X, W, B, R):
    """C[j, i] = min_{s >= 0} sum_V W (X_j - s B R_i)^2."""
    BR = R * B[None, :]                                             # (ni, nb)
    A = (W * X).T @ BR.T                                            # (nc, ni)
    D = W.T @ (BR ** 2).T
    sx2 = (W * X * X).sum(0)
    return sx2[:, None] - np.where(A > 0, A * A / np.maximum(D, 1e-30), 0.0)


# ----------------------------------------------------------------------------- nuisance grids
def gate_maps(level, mags=MAGS):
    """Gate calibrations allowed by a miscalibrated/mixed profile at this level (V_cnp, dV_per_nu, c_nl)."""
    L = LEVEL_SCALE[level]
    out = []
    for s1, s2, s3 in itertools.product((-1, 1), repeat=3):
        for m1, m2, m3 in itertools.product(mags, repeat=3):
            out.append((s1 * 0.5 * L * m1, DV * (1 + s2 * 0.03 * L * m2), s3 * 0.05 * L * m3))
    return np.array(out)


def shift_grid(level, mags=SHIFT_MAGS):
    L = LEVEL_SCALE[level]
    v = [s * 0.5 * L * m for s in (-1, 1) for m in mags]
    return [(d, g) for d in v for g in v]


def index_maps(c, gate, maps):
    """(n_maps, n_col) nearest theory index for each gate map."""
    offset, slope, curve = np.asarray(maps).T[:, :, None]
    linear = np.abs(curve) < 1e-12
    a = np.where(linear, 1., curve)
    margin = slope * slope - 4.0 * a * (offset - gate)
    nu = np.where(linear, (gate-offset)/slope, (-slope + np.sqrt(np.maximum(margin,0.0))) / (2*a))
    return c.nearest(nu).astype(np.int32)


@njit(cache=True, fastmath={"reassoc","contract"})
def score_shifts(bias, nu, w0, dw, rows, shifts, IDX, wx, weight, sx2):
    # Interpolate for each shift. For each column, score only theory nodes
    # actually visited by an admissible gate map. Re-use each loss across gates.
    nc, ne = len(sx2), len(bias)
    nr = len(nu)
    costs = np.empty((nc,nr),dtype=np.float64)
    lo = np.full(nc,nr,dtype=np.int32)
    hi = np.full(nc,0,dtype=np.int32)
    for m in range(len(IDX)):
        for j in range(nc):
            k = IDX[m,j]
            if k < lo[j]: lo[j]=k
            if k > hi[j]: hi[j]=k
    best, best_shift, best_map = np.inf, -1, -1
    spectra = np.empty((nr,ne),dtype=np.float64)
    for si in range(len(shifts)):
        for k in range(nr):
            offset=shifts[si,0]+shifts[si,1]*nu[k]
            for i in range(ne):
                pos=((bias[i]-offset)-w0)/dw
                i0=max(0,min(int(np.floor(pos)),rows.shape[1]-2))
                frac=max(0.,min(1.,pos-i0))
                spectra[k,i]=rows[k,i0]*(1.-frac)+rows[k,i0+1]*frac
        for j in range(nc):
            for k in range(lo[j],hi[j]+1):
                # Allow vector reductions and fused products,
                # without assuming away non-finite observations.
                top=0.
                bottom=0.
                for i in range(ne):
                    f=spectra[k,i]
                    top+=wx[j,i]*f
                    bottom+=weight[j,i]*f*f
                costs[j,k]=sx2[j]-(top*top/max(bottom,1.e-30) if top>0 else 0.)
        for m in range(len(IDX)):
            v=0.
            for j in range(nc):
                v+=costs[j,IDX[m,j]]
            if v<best:
                best=v
                best_map=m
                best_shift=si
    return best,best_shift,best_map


# ----------------------------------------------------------------------------- the fitter
class Fitter:
    def __init__(self, level, names=None, kmags=(0.7, 1.0, 1.3), ablation="none", prior_level=None):
        """ablation: 'none' | 'no-gate' (nominal gate only) | 'no-shift' (dE0 = gamma = 0) | 'no-background'.
        prior_level: use the nuisance bands of another level (prior-misspecification check)."""
        self.ablation = ablation
        level = prior_level or level
        self.level = level
        self.L = LEVEL_SCALE[level]
        self.kernels = level_kernels(self.L, kmags)
        self.knames = [k for k in self.kernels if k != "none"]
        self.index = {r["name"]: r for r in ch.theory_index()}
        self.names = sorted(self.index) if names is None else list(names)
        self.cas = {n: Cascade(n, self.kernels) for n in self.names}
        self.maps = gate_maps(level)
        self.shifts = shift_grid(level)
        if ablation == "no-gate":
            self.maps = np.array([(0.0, DV, 0.0)])
        if ablation == "no-shift":
            self.shifts = [(0.0, 0.0)]
        r_nom = min(0.15 * self.L, 0.3)
        self.rgrid = sorted({min(0.15 * self.L * m, 0.3) for m in kmags})
        self.r_nom = r_nom

    # -- background: X ~ s_j (1 + b . phi(V)) M_ij, fitted by alternating weighted least squares
    def fit_background(self, X, W, M, bias, n_iter=4):
        phi = bg_basis(bias)
        b = np.zeros(phi.shape[0])
        for _ in range(n_iter):
            B = 1 + b @ phi
            BM = B[:, None] * M
            s = np.maximum((W * X * BM).sum(0) / np.maximum((W * BM * BM).sum(0), 1e-30), 0)
            R = X - s[None, :] * M                                    # residual against B = 1 part
            D = s[None, None, :] * M[None] * phi[:, :, None]          # (k, nb, nc)
            G = np.einsum("kvc,lvc,vc->kl", D, D, W)
            h = np.einsum("kvc,vc,vc->k", D, R, W)
            b = np.linalg.solve(G + 1e-9 * np.eye(len(b)), h)
        B = 1 + b @ phi
        BM = B[:, None] * M
        s = np.maximum((W * X * BM).sum(0) / np.maximum((W * BM * BM).sum(0), 1e-30), 0)
        chi2 = float((W * (X - s[None, :] * BM) ** 2).sum())
        return B, chi2

    def stage1(self, X, W, B, bias, gate):
        """Best chi^2 per (cascade, profile) and the nuisance configuration that achieves it."""
        res = {}
        nominal = (0.0, DV, 0.0)
        idx_cache = {}
        # Absorb the common background into the design once for each pass.
        wx = np.ascontiguousarray((W * X * B[:,None]).T)
        weight = np.ascontiguousarray((W * (B[:,None]**2)).T)
        sx2 = (W * X * X).sum(0)
        shifts = np.asarray(self.shifts)
        for n in self.names:
            c = self.cas[n]
            # Several cascades share endpoints and length but have different unconverged interior points.
            key = c.nu.tobytes()
            if key not in idx_cache:
                idx_cache[key] = (c.nearest(gate_to_nu(gate, *nominal)), index_maps(c, gate, self.maps))
            idx0, IDX = idx_cache[key]
            cols = np.arange(len(gate))
            best = {}
            # noisy-tip: no resolution, no shifts, nominal gate
            C = table(X, W, B, theory_on_bias(c, bias, "none"))
            best["noisy-tip"] = (float(C[cols, idx0].sum()), dict(gate=nominal, k="none", r=0.0, dE0=0.0, gamma=0.0))
            # warm-broad: resolution x c-weight, nominal gate (sigma_nu refined later)
            bw = (np.inf, None)
            for k in self.knames:
                for r in self.rgrid:
                    C = table(X, W, B, theory_on_bias(c, bias, k, r))
                    v = float(C[cols, idx0].sum())
                    if v < bw[0]:
                        bw = (v, dict(gate=nominal, k=k, r=r, dE0=0.0, gamma=0.0))
            best["warm-broad"] = bw
            # miscalibrated: gate maps x shifts, no resolution; mixed: same with nominal resolution and c weight
            for prof, k, r in (("miscalibrated", "none", 0.0), ("mixed", "res1.00", self.r_nom)):
                rows = c.rows(c.nu, k, r)
                loss, si, m = score_shifts(bias,c.nu,c.w0,c.dw,rows,shifts,IDX,wx,weight,sx2)
                d,g = self.shifts[si]
                best[prof] = (float(loss), dict(gate=tuple(self.maps[m]),k=k,r=r,dE0=d,gamma=g))
            res[n] = best
        return res

    def render_cfg(self, n, cfg, bias, gate, sigma_nu=0.0):
        c = self.cas[n]
        nu = gate_to_nu(gate, *cfg["gate"])
        return c.render(bias, nu, cfg["k"], cfg["r"], sigma_nu, cfg["dE0"], cfg["gamma"]).astype(float)

    def run(self, didv, bias, gate):
        X, W = prepare(didv, bias)
        bias = np.asarray(bias, float); gate = np.asarray(gate, float)
        B = np.ones(len(bias))
        r1 = self.stage1(X, W, B, bias, gate)
        if self.ablation == "no-background":
            return dict(chi2={n: {p: r1[n][p][0] for p in PROFILES} for n in r1},
                        cfg={n: {p: r1[n][p][1] for p in PROFILES} for n in r1}, B=B, npix=X.size)
        # background from the best configuration, then a second pass
        n0, p0 = min(((n, p) for n in r1 for p in PROFILES), key=lambda t: r1[t[0]][t[1]][0])
        B, _ = self.fit_background(X, W, self.render_cfg(n0, r1[n0][p0][1], bias, gate), bias)
        r2 = self.stage1(X, W, B, bias, gate)
        return dict(chi2={n: {p: r2[n][p][0] for p in PROFILES} for n in r2},
                    cfg={n: {p: r2[n][p][1] for p in PROFILES} for n in r2}, B=B, npix=X.size)
