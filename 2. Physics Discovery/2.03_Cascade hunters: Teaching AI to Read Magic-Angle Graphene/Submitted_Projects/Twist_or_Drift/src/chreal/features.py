"""Cascade features with explicit units, defined identically for measured and theoretical maps.

A map is M (n_nu, n_E): rows are fillings, columns energies E (meV; bias in mV for STM). All features follow the
starter kit (`cascade_hunters.features`) and the organisers' QMC check (pinned: the strongest peak within
|E| <= emax lies within tol of E_F), evaluated on a common filling grid so that step size cannot create jumps.

  ridge(nu)           energy of the strongest maximum within |E| <= emax after Gaussian smoothing     [meV]
  pinned window       per inter-integer interval (n, n+1): summed width of fillings with |ridge| <= tol  [nu]
  reset               per integer n: filling of the largest ridge jump (>= jump meV) within n +- 0.5      [nu]
  branch energy       per interval: energy of the strongest maximum outside the pinned zone
                      (tol_b < |E| <= emax), median over the middle of the interval (n + 0.35 .. n + 0.65)  [meV]
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from cascade_hunters._pseudoexp import broaden

DEFAULT = dict(emax=60.0, tol=4.0, smooth=1.5, jump=8.0, tol_branch=6.0, dnu=0.1)


def to_common_grid(nu, M, dnu=0.1, nu_lo=-4.0, nu_hi=4.0, mode="mean"):
    """Rows of M (n_nu, n_E) on filling bins centred on multiples of dnu. Empty bins -> NaN rows.

    mode="mean" averages the rows in a bin (measured maps: noise reduction); mode="nearest" takes the row closest
    to the bin centre (theory maps: point sampling, as the IPT grid itself)."""
    nu = np.asarray(nu, float)
    centres = np.round(np.arange(np.ceil(nu_lo / dnu - 1e-9), np.floor(nu_hi / dnu + 1e-9) + 1) * dnu, 6)
    b = np.round(nu / dnu).astype(int)
    out = np.full((len(centres), M.shape[1]), np.nan)
    for i, c in enumerate(centres):
        sel = np.where(b == int(round(c / dnu)))[0]
        if len(sel):
            out[i] = M[sel].mean(0) if mode == "mean" else M[sel[np.argmin(np.abs(nu[sel] - c))]]
    return centres, out


def _detrend(M, E, deg):
    if deg < 0:
        return M
    V = np.vander(E / np.abs(E).max(), deg + 1)
    ok = np.isfinite(M).all(1)
    out = np.full_like(M, np.nan)
    out[ok] = M[ok] - (np.linalg.lstsq(V, M[ok].T, rcond=None)[0].T @ V.T)
    return out


def _peak(E, y):
    """Sub-grid position of the maximum of y (parabola through the three points around the argmax)."""
    i = int(np.argmax(y))
    if 0 < i < len(y) - 1:
        a, b, c = y[i - 1], y[i], y[i + 1]
        den = a - 2 * b + c
        if den < 0:
            return E[i] + 0.5 * (a - c) / den * (E[1] - E[0]), b
    return E[i], y[i]


def ridge(M, E, emax=60.0, smooth=1.5, detrend=-1):
    """Ridge energy per filling row (NaN for empty rows). detrend >= 0 removes a polynomial background first."""
    sel = np.abs(E) <= emax + 1e-9
    Es = E[sel]
    Ms = _detrend(np.asarray(M, float)[:, sel], Es, detrend)
    out = np.full(len(Ms), np.nan)
    for i, row in enumerate(Ms):
        if np.isfinite(row).all():
            out[i] = _peak(Es, gaussian_filter1d(row, max(smooth / (Es[1] - Es[0]), 1e-3)))[0]
    return out


def side_branch(M, E, emax=60.0, smooth=1.5, tol_branch=6.0, detrend=-1):
    """Energy of the strongest maximum with tol_branch < |E| <= emax per filling row (interior maxima only)."""
    sel = np.abs(E) <= emax + 1e-9
    Es = E[sel]
    Ms = _detrend(np.asarray(M, float)[:, sel], Es, detrend)
    out = np.full(len(Ms), np.nan)
    side = np.abs(Es) > tol_branch
    for i, row in enumerate(Ms):
        if not np.isfinite(row).all():
            continue
        y = gaussian_filter1d(row, max(smooth / (Es[1] - Es[0]), 1e-3))
        loc = np.zeros(len(y), bool)
        loc[1:-1] = (y[1:-1] >= y[:-2]) & (y[1:-1] >= y[2:])
        cand = np.where(loc & side)[0]
        if len(cand):
            out[i] = Es[cand[np.argmax(y[cand])]]
    return out


def extract(nu, M, E, emax=60.0, tol=4.0, smooth=1.5, jump=8.0, tol_branch=6.0, dnu=0.1, detrend=-1, mode="mean"):
    """Feature table of one map on the common filling grid. Returns dict of arrays keyed by integer/interval."""
    emax = min(emax, float(np.abs(E).max()))
    g, Mg = to_common_grid(nu, M, dnu, mode=mode)
    r = ridge(Mg, E, emax, smooth, detrend)
    br = side_branch(Mg, E, emax, smooth, tol_branch, detrend)
    pinned = np.abs(r) <= tol
    ints = np.arange(-4, 4)
    width = np.full(8, np.nan); start = np.full(8, np.nan); end = np.full(8, np.nan); branch = np.full(8, np.nan)
    cover = np.zeros(8)
    for k, n in enumerate(ints):                                   # interval (n, n+1)
        sel = (g > n + 1e-6) & (g < n + 1 - 1e-6) & np.isfinite(r)
        cover[k] = sel.sum() * dnu
        if sel.sum() >= 5:                                         # at least half of the interval observed
            width[k] = pinned[sel].sum() * dnu
            if pinned[sel].any():
                start[k], end[k] = g[sel][pinned[sel]][0], g[sel][pinned[sel]][-1]
            mid = (g >= n + 0.35 - 1e-6) & (g <= n + 0.65 + 1e-6) & np.isfinite(br)
            if mid.sum() >= 2:
                branch[k] = np.median(br[mid])
    reset = np.full(9, np.nan); reset_jump = np.full(9, np.nan)
    d = np.abs(np.diff(r)); mid_nu = 0.5 * (g[1:] + g[:-1])
    for k, n in enumerate(np.arange(-4, 5)):
        sel = (mid_nu >= n - 0.5) & (mid_nu <= n + 0.5) & np.isfinite(d)
        if sel.any() and d[sel].max() >= jump:
            j = np.where(sel)[0][np.argmax(d[sel])]
            reset[k], reset_jump[k] = mid_nu[j], d[j]
    return dict(nu=g, ridge=r, branch_curve=br, pinned=pinned & np.isfinite(r), intervals=ints, width=width,
                start=start, end=end, branch=branch, coverage=cover, integers=np.arange(-4, 5), reset=reset,
                reset_jump=reset_jump, params=dict(emax=emax, tol=tol, smooth=smooth, jump=jump, tol_branch=tol_branch,
                                                   dnu=dnu, detrend=detrend))


def theory_map(item, w, T_K, V_mod, r_cf=0.0, sigma_E=0.0, E=None, total=False):
    """Theory map (n_nu, n_E) seen with an instrument resolution: A_f + r_cf A_c (or f + c), broadened, on E."""
    L = item["Af"] + (1.0 if total else r_cf) * item["Ac"]
    with np.errstate(over="ignore"):
        Lb = broaden(L, w, T_K, V_mod, sigma_E)
    if E is None:
        return w, Lb
    return E, np.array([np.interp(E, w, row) for row in Lb])
