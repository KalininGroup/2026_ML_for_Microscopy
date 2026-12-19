"""Shared code of the solver-discrepancy transfer study (post-seal research; no prediction depends on it).

Question: can the discrepancy between the approximate solver (IPT) and the CT-QMC reference be learned as a
low-complexity transport of the energy and filling axes at one temperature and transferred to another temperature and
to fillings that were not used for learning? Protocol: results/transfer_model/PREREG_TRANSFER.md.

Conventions. Energies in meV, fillings in electrons per moire cell relative to charge neutrality (nu >= 0 only; both
models are particle-hole symmetric). "Total" spectrum = A_f + kappa * A_c with kappa = 1 (the solver's A_f and A_c
integrate to 4 and 8, the CT-QMC total to 24, so kappa = 1 is the total up to a factor 2). The cost is the total
variation between unit-area spectra on |w| <= 40 meV after 1.5 meV Gaussian smoothing (Codex's "main" metric in
thermal_reference.json).
"""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

if not hasattr(np, "trapezoid"):                                     # NumPy < 2
    np.trapezoid = np.trapz

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/transfer_model"
QMC_FILES = {11.6: ("cascade_plot_2", "aw_tot.dat"), 46.4: ("cascade_plot_6", "Aw_tot.dat")}
TEMP_DIRS = {6.0: "th105_e06_r8_T060", 11.6: "th105_e06_r8_T116", 23.2: "th105_e06_r8_T232", 46.4: "th105_e06_r8_T464"}
HALF = 40.0            # evaluation window, meV
SMOOTH = 1.5           # Gaussian smoothing, meV
WPROC = 250.0          # processing window, meV
E_EVAL = np.arange(-HALF, HALF + 1e-9, 0.25)
E_FEAT = np.arange(-60.0, 60.0 + 1e-9, 0.25)
W_WIDE = np.arange(-100.0, 100.0 + 1e-9, 0.25)
TARGETS = np.round(np.arange(0.0, 3.5 + 1e-9, 0.1), 1)
FOLDS = {"even": ((0, 2), (1, 3)), "odd": ((1, 3), (0, 2))}       # name: (training intervals, test intervals)
MAX_GAP = 0.2          # largest gap between converged IPT rows across which a warped source may be interpolated
QMC_MAX_GAP = 0.1      # largest gap between CT-QMC occupations across which a target filling may be interpolated
QMC_INFO = {}


def data_dir():
    return Path(os.environ.get("CASCADE_HUNTERS_DATA", "/data"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- loading
def load_qmc(T):
    """CT-QMC total local spectrum: occupation (sorted), w, A[n_nu, n_w]. Rows are sorted together with their spectra."""
    folder, fname = QMC_FILES[T]
    cache = Path(os.environ.get("TRANSFER_CACHE", "/scratch/transfer_cache")) / f"qmc_{folder}_v2.npz"
    src = data_dir() / "theory/qmc" / folder / fname
    if cache.exists():
        z = np.load(cache)
        if str(z["sha"]) == sha256(src):
            QMC_INFO[T] = json.loads(str(z["info"]))
            return z["nu"], z["w"], z["A"]
    d = np.loadtxt(src)
    d = d[np.lexsort((d[:, 1], d[:, 0]))]                           # occupation blocks, each sorted in energy
    occ, start, count = np.unique(d[:, 0], return_index=True, return_counts=True)
    w = d[start[0]:start[0] + count[0], 1].copy()                   # energy axis of the first block is the reference
    A = np.empty((len(occ), len(w)))
    n_regrid = 0
    for i, (s, c) in enumerate(zip(start, count)):                  # a block on another energy axis is interpolated
        wi, ai = d[s:s + c, 1], d[s:s + c, 2]
        if c == len(w) and np.array_equal(wi, w):
            A[i] = ai
        else:
            A[i] = np.interp(w, wi, ai); n_regrid += 1
    nu = occ - 12.0
    QMC_INFO[T] = dict(rows=int(len(nu)), nu_min=float(nu.min()), nu_max=float(nu.max()), dnu_max=float(np.diff(nu).max()),
                       n_w=int(len(w)), w_min=float(w[0]), w_max=float(w[-1]), dw_min=float(np.diff(w).min()),
                       dw_max=float(np.diff(w).max()), blocks_regridded=n_regrid)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, nu=nu, w=w, A=A, sha=sha256(src), info=json.dumps(QMC_INFO[T]))
    except OSError:
        pass
    return nu, w, A


def qmc_info(T):
    """Shape of the CT-QMC table at temperature T (rows, ranges, spacings, blocks that needed an energy regrid)."""
    load_qmc(T)
    return QMC_INFO[T]


def qmc_support(T, targets=None):
    """True where the CT-QMC table brackets the target filling with rows at most QMC_MAX_GAP apart (or has the row)."""
    nu, _, A = load_qmc(T)
    rows, _ = interp_rows(nu, A[:, :2], TARGETS if targets is None else targets, max_gap=QMC_MAX_GAP)
    return np.isfinite(rows).all(axis=1)


def load_ipt(T, root=None):
    """IPT run at (1.05 deg, 6, 0.8) and temperature T: converged rows only, with the solver's actual occupation."""
    d = Path(root or os.environ.get("TRANSFER_IPT", OUT / "inputs")) / TEMP_DIRS[T]
    with np.load(d / "spectrum.npz") as z:
        nu_nom, w, Af, Ac = (np.asarray(z[k], float) for k in ("nu", "w", "Af", "Ac"))
    conv = {round(float(r["nu"]), 3): r for r in csv.DictReader(open(d / "convergence.csv"))}
    occ = np.array([float(conv[round(v, 3)]["solver_nu"]) for v in nu_nom])
    assert all(conv[round(v, 3)]["converged"] == "True" for v in nu_nom) and np.all(np.diff(occ) > 0)
    return dict(T=T, nu_nom=nu_nom, nu=occ, w=w, Af=Af, Ac=Ac)


def total(ipt, kappa=1.0):
    return ipt["Af"] + kappa * ipt["Ac"]


# ---------------------------------------------------------------- spectra on an evaluation grid
def uniform_axis(w, A):
    """(w, A) on a uniform energy axis. A uniform axis is returned untouched; a non-uniform one is resampled linearly
    at its finest spacing (not finer than 0.02 meV), so that the Gaussian smoothing below has a defined width."""
    d = np.diff(w)
    if d.max() - d.min() <= 1e-6 * d.max():
        return w, A
    wu = np.arange(w[0], w[-1] + 1e-9, max(float(d.min()), 0.02))
    return wu, np.array([np.interp(wu, w, r) for r in np.atleast_2d(A)])


def to_eval(A, w, smooth=SMOOTH, E=E_EVAL, normalize=True):
    """Smooth, sample on E and (optionally) normalise to unit area on E. A: (n_rows, n_w)."""
    A = np.atleast_2d(np.asarray(A, float))
    w, A = uniform_axis(w, A)
    S = gaussian_filter1d(A, smooth / (w[1] - w[0]), axis=-1, mode="nearest") if smooth > 0 else A
    P = np.clip(np.array([np.interp(E, w, r) for r in S]), 0.0, None)
    return P / np.trapezoid(P, E, axis=-1)[:, None] if normalize else P


def tv_rows(P, Q, E=E_EVAL):
    """Total variation per row between unit-area spectra (0 = identical, 1 = disjoint)."""
    return 0.5 * np.trapezoid(np.abs(P - Q), E, axis=-1)


def interp_rows(nu_src, A, nu_new, max_gap=None):
    """Linear interpolation of rows in filling. Returns (rows, gap); forbidden rows are NaN."""
    nu_new = np.atleast_1d(np.asarray(nu_new, float))
    j = np.clip(np.searchsorted(nu_src, nu_new, side="right") - 1, 0, len(nu_src) - 2)
    lo, hi = nu_src[j], nu_src[j + 1]
    t = (nu_new - lo) / (hi - lo)
    out = (1 - t)[:, None] * A[j] + t[:, None] * A[j + 1]
    on_row = (np.abs(nu_new - lo) < 2e-3) | (np.abs(nu_new - hi) < 2e-3)   # an existing row needs no interpolation
    gap = np.where(on_row, 0.0, hi - lo)
    bad = (nu_new < nu_src[0] - 2e-3) | (nu_new > nu_src[-1] + 2e-3)
    if max_gap is not None:
        bad |= gap > max_gap + 1e-6
    out[bad] = np.nan
    return out, gap


def qmc_ph_consistency(T, targets=TARGETS):
    """Cost between the CT-QMC spectrum at +nu and the energy-mirrored spectrum at -nu, per target (NaN where the
    table does not cover both). A diagnostic scale of the target's own inconsistency (statistical error, analytic
    continuation, interpolation, any asymmetry of the model); not a pure estimate of noise."""
    nu, w, A = load_qmc(T)
    t = np.asarray(targets, float)
    rp, _ = interp_rows(nu, A, t, max_gap=QMC_MAX_GAP); rm, _ = interp_rows(nu, A, -t, max_gap=QMC_MAX_GAP)
    ok = np.isfinite(rp).all(axis=1) & np.isfinite(rm).all(axis=1)
    out = np.full(len(t), np.nan)
    if ok.any():
        out[ok] = tv_rows(to_eval(rp[ok], w), to_eval(rm[ok][:, ::-1], -w[::-1]))
    return out


def qmc_rows(T, targets=TARGETS, smooth=SMOOTH, E=E_EVAL, normalize=True):
    """CT-QMC rows interpolated in occupation to the target fillings and sampled on E."""
    nu, w, A = load_qmc(T)
    rows, _ = interp_rows(nu, A, targets)
    return to_eval(rows, w, smooth, E, normalize)


# ---------------------------------------------------------------- corrections
def warp(nu, q):
    """Reset-timing warp of the fractional filling: piecewise linear through (0,0), (.25,q1), (.75,q2), (1,1).

    The corrected spectrum at filling nu is the IPT spectrum at warp(nu). Integers are fixed points."""
    nu = np.asarray(nu, float)
    if q is None:
        return nu
    n = np.floor(nu + 1e-9)
    return n + np.interp(nu - n, [0.0, 0.25, 0.75, 1.0], [0.0, q[0], q[1], 1.0])


def unwarp(nu, q):
    """Inverse of warp: the filling at which an IPT row computed at nu appears after the correction."""
    nu = np.asarray(nu, float)
    if q is None:
        return nu
    n = np.floor(nu + 1e-9)
    return n + np.interp(nu - n, [0.0, q[0], q[1], 1.0], [0.0, 0.25, 0.75, 1.0])


def energy_map(w, kind, p):
    """Monotone map of the energy axis, w_IPT -> w_corrected."""
    if kind == "identity":
        return w.copy()
    if kind == "dilation":
        return p[0] * w
    if kind == "two_sided":
        return np.where(w < 0, p[0] * w, p[1] * w)
    if kind == "knee":                                              # |w| <= wk untouched, slopes s-, s+ beyond
        sm, sp, wk = p
        a = np.abs(w)
        return np.sign(w) * np.where(a <= wk, a, wk + np.where(w < 0, sm, sp) * (a - wk))
    if kind == "table":                                             # p = (w_grid, displacement); constant beyond the grid
        Tw = w + np.interp(w, p[0], p[1])
        return np.maximum.accumulate(Tw) + 1e-9 * np.arange(len(w))
    raise ValueError(kind)


def pushforward(A, w, Tw):
    """Move the spectral weight of rows A(w) along the monotone map w -> Tw; density returned on the same grid."""
    A = np.atleast_2d(A)
    F = np.concatenate([np.zeros((len(A), 1)), np.cumsum(0.5 * (A[:, 1:] + A[:, :-1]) * np.diff(w), axis=1)], axis=1)
    out = np.empty_like(A)
    for i in range(len(A)):
        out[i] = np.gradient(np.interp(w, Tw, F[i], left=0.0, right=F[i, -1]), w)
    return out


SPECS = {  # name: (energy map, number of energy parameters, reset-timing warp?)
    "C0": ("identity", 0, False), "C1": ("dilation", 1, False), "C2": ("two_sided", 2, False),
    "C3": ("two_sided", 2, True), "C4": ("knee", 3, True), "W": ("identity", 0, True)}
BOUNDS = dict(s=(0.35, 2.0), wk=(0.0, 30.0), q1=(0.05, 0.60), q2=(0.40, 0.95), dq=0.05)


def unpack(name, x):
    kind, ne, has_w = SPECS[name]
    return kind, np.asarray(x[:ne], float), (np.asarray(x[ne:ne + 2], float) if has_w else None)


def feasible(name, x):
    kind, pe, q = unpack(name, x)
    ok = True
    if kind in ("dilation", "two_sided"):
        ok &= bool(np.all((pe >= BOUNDS["s"][0]) & (pe <= BOUNDS["s"][1])))
    if kind == "knee":
        ok &= bool(np.all((pe[:2] >= BOUNDS["s"][0]) & (pe[:2] <= BOUNDS["s"][1]))) and BOUNDS["wk"][0] <= pe[2] <= BOUNDS["wk"][1]
    if q is not None:
        ok &= BOUNDS["q1"][0] <= q[0] <= BOUNDS["q1"][1] and BOUNDS["q2"][0] <= q[1] <= BOUNDS["q2"][1] and q[1] - q[0] >= BOUNDS["dq"]
    return bool(ok)


class Source:
    """IPT total spectrum restricted to the processing window."""

    def __init__(self, ipt, kappa=1.0):
        sel = np.abs(ipt["w"]) <= WPROC + 1e-9
        self.w, self.nu, self.A, self.T = ipt["w"][sel], ipt["nu"], total(ipt, kappa)[:, sel], ipt["T"]

    def corrected(self, name, x, targets, max_gap=MAX_GAP, table=None):
        """Corrected spectra at the target fillings on the processing grid, and fallback flags.

        If the warped source of a target cannot be interpolated under the missing-state rule, the warp is switched
        off for that target (energy map kept) and the row is flagged. Rows stay NaN only if the unwarped target
        itself is unavailable."""
        kind, pe, q = unpack(name, x) if name in SPECS else ("table", table, None)
        targets = np.atleast_1d(np.asarray(targets, float))
        rows, _ = interp_rows(self.nu, self.A, warp(targets, q), max_gap=max_gap)
        fb = ~np.isfinite(rows).all(axis=1) if q is not None else np.zeros(len(rows), bool)
        if fb.any():
            rows[fb], _ = interp_rows(self.nu, self.A, targets[fb], max_gap=max_gap)
        ok = np.isfinite(rows).all(axis=1)
        if ok.any():
            rows[ok] = pushforward(rows[ok], self.w, energy_map(self.w, kind, pe))
        return rows, fb

    def predict(self, name, x, targets, max_gap=MAX_GAP, table=None, smooth=SMOOTH, E=E_EVAL, normalize=True):
        rows, fb = self.corrected(name, x, targets, max_gap, table)
        ok = np.isfinite(rows).all(axis=1)
        out = np.full((len(rows), len(E)), np.nan)
        if ok.any():
            out[ok] = to_eval(rows[ok], self.w, smooth, E, normalize)
        return out, fb

    def has_row(self, targets, tol=2e-3):
        """True where IPT converged at the target filling itself."""
        return np.abs(self.nu[None, :] - np.atleast_1d(targets)[:, None]).min(axis=1) < tol


def starts(name):
    kind, ne, has_w = SPECS[name]
    e = {"identity": [[]], "dilation": [[s] for s in (0.6, 0.8, 1.0, 1.2)],
         "two_sided": [[a, b] for a in (0.6, 0.8, 1.0) for b in (0.6, 0.8, 1.0)],
         "knee": [[a, b, k] for a in (0.6, 1.0) for b in (0.6, 1.0) for k in (5.0, 15.0)]}[kind]
    ws = [[0.25, 0.75], [0.40, 0.70], [0.15, 0.85]] if has_w else [[]]
    return [np.array(a + b, float) for a in e for b in ws]


def fit(src, name, Q, targets, rows):
    """Minimise the mean TV on the training rows. Deterministic multi-start Nelder-Mead. Returns (x, cost, n_eval)."""
    n_eval = [0]

    def cost(x):
        n_eval[0] += 1
        if not feasible(name, x):
            return 2.0
        P, _ = src.predict(name, x, targets[rows])                 # rows are frozen: a warp cannot drop any
        c = float(tv_rows(P, Q[rows]).mean())
        assert np.isfinite(c), "a learning row has no defined cost (it should have been excluded as unusable)"
        return c

    if SPECS[name][1] + 2 * SPECS[name][2] == 0:
        return np.array([]), cost(np.array([])), 1
    best = None
    for x0 in starts(name):
        r = minimize(cost, x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=600))
        if best is None or r.fun < best.fun - 1e-9:
            best = r
    return best.x, float(best.fun), n_eval[0]


# ---------------------------------------------------------------- non-parametric pooled transport (N1)
def ot_table(src, Q_wide, targets, rows):
    """Median over training rows of the 1-D optimal-transport displacement IPT -> CT-QMC on |w| <= 100 meV.

    Q_wide: CT-QMC rows at the targets on W_WIDE (smoothed, not normalised). No parameter is fitted."""
    A, _ = interp_rows(src.nu, src.A, targets[rows], max_gap=MAX_GAP)
    ok = np.isfinite(A).all(axis=1)
    S = to_eval(A[ok], src.w, SMOOTH, W_WIDE, normalize=False)
    disp = []
    for p, q in zip(S, Q_wide[rows][ok]):
        Fp = np.cumsum(np.clip(p, 1e-12, None)); Fp /= Fp[-1]
        Fq = np.cumsum(np.clip(q, 1e-12, None)); Fq /= Fq[-1]
        disp.append(np.interp(Fp, Fq, W_WIDE) - W_WIDE)
    return W_WIDE, np.median(disp, axis=0)


# ---------------------------------------------------------------- folds
def interval_of(targets):
    """Integer interval of a target filling; -1 for the integer (boundary) rows themselves."""
    t = np.asarray(targets, float)
    return np.where(np.abs(t - np.round(t)) < 1e-6, -1, np.floor(t + 1e-9).astype(int))
