"""Nuisance-aware cascade matcher.

For every grid cascade, fit the instrument distortions that move features along the axes (gate-to-filling map:
offset, lever arm, non-linearity; bias offset; tip gating) by exhaustive search over the level's prior range,
and score the match by the Pearson correlation of the column-normalised, smoothed maps (the baseline's metric).
The distortions that do not move features (noise, broadening, background) are left to the metric, as in the
baseline, which already matches those profiles. Hot loops are in C (fastmatch.c).
"""
import ctypes, os, subprocess
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
import cascade_hunters as ch

EMAX, SMOOTH, DV, DNU = 60.0, 1.5, 9.5, 0.1
JIT = np.array([0.7, 0.85, 1.0, 1.15, 1.3])          # the generator draws every magnitude from 0.7-1.3 x nominal
LEVEL_SCALE = {"easy": 0.5, "medium": 1.0, "hard": 2.0}
NOMINAL = dict(V_cnp=0.5, dV_rel=0.03, c_nl=0.05, dE0=0.5, gamma=0.5)   # level x1 magnitudes (cascade_hunters.forward.FAMILIES)
SHIFT_STEP = 0.25                                     # meV, the theory grid step

_here = Path(__file__).resolve().parent
_so = _here / "libfastmatch.so"
if not _so.exists() or _so.stat().st_mtime < (_here / "fastmatch.c").stat().st_mtime:
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(_here / "fastmatch.c"), "-o", str(_so), "-lm"],
                   check=True)
_lib = ctypes.CDLL(str(_so))
_d = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_i = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_lib.dots_candidate.argtypes = [_d, ctypes.c_int, ctypes.c_int, _d, _d, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                                ctypes.c_double, _i, _i, ctypes.c_int, ctypes.c_double, ctypes.c_double, _d,
                                ctypes.c_int, _d]
_lib.search_candidate.argtypes = [_d, ctypes.c_int, ctypes.c_int, ctypes.c_int, _i, _d, ctypes.c_int, ctypes.c_int, _i,
                                  _i, ctypes.c_int, _i, _i, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                  ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
                                  ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
                                  ctypes.POINTER(ctypes.c_int)]


def gate_to_nu(gate, V_cnp, dV, c_nl):
    """Inverse of V_g = V_cnp + nu*dV + c_nl*nu^2 (same as the generator)."""
    gate = np.asarray(gate, float)
    if abs(c_nl) < 1e-12:
        return (gate - V_cnp) / dV
    return (-dV + np.sqrt(dV * dV - 4 * c_nl * (V_cnp - gate))) / (2 * c_nl)


def nearest_row(tnu, x):
    """Index of the nearest theory filling (the generator's rule: nearest point, never a blend), for any array x."""
    x = np.clip(np.asarray(x, float), tnu[0], tnu[-1])
    j = np.clip(np.searchsorted(tnu, x), 1, len(tnu) - 1)
    left = tnu[j - 1]; right = tnu[j]
    return np.where(np.abs(x - left) <= np.abs(right - x), j - 1, j).astype(np.int64)


def prep(didv, bias, emax=EMAX):
    """Data map as the baseline sees it: clip at 0, smooth 1.5 meV along bias, keep |V| <= emax (60 mV),
    normalise every gate column to unit mean."""
    M = np.clip(np.asarray(didv, float), 0, None)
    M = gaussian_filter1d(M, SMOOTH / (bias[1] - bias[0]), axis=0)
    sel = np.abs(bias) <= emax
    M = M[sel]
    return M / (M.mean(0, keepdims=True) + 1e-12), np.asarray(bias, float)[sel]


def prep_highpass(didv, bias, emax=EMAX, highpass=10.0):
    """prep(), then remove the slow background along bias (Gaussian of `highpass` meV) and add 1 back. Used for real
    data, whose static background (tip DOS, transmission, setpoint) is unlike any theory."""
    X, Vw = prep(didv, bias, emax)
    return X - gaussian_filter1d(X, highpass / (Vw[1] - Vw[0]), axis=0, mode="nearest") + 1.0, Vw


def hypotheses(level, jit=JIT):
    """Gate maps and bias shifts of the level's prior. Type 0: nominal map and no shift (profiles noisy-tip and
    warm-broad); type 1: every axis distortion on, each with a random sign (profiles miscalibrated and mixed)."""
    L = LEVEL_SCALE[level]
    sj = np.concatenate([-jit, jit])
    gates = [(0.0, DV, 0.0)]
    gates += [(a, DV * (1 + b), c) for a in sj * NOMINAL["V_cnp"] * L for b in sj * NOMINAL["dV_rel"] * L
              for c in sj * NOMINAL["c_nl"] * L]
    gtype = np.array([0] + [1] * (len(gates) - 1), np.int32)
    shifts = [(0.0, 0.0)] + [(a, b) for a in sj * NOMINAL["dE0"] * L for b in sj * NOMINAL["gamma"] * L]
    stype = np.array([0] + [1] * (len(shifts) - 1), np.int32)
    return np.array(gates), gtype, np.array(shifts), stype


class Theory:
    """Smoothed f-projected spectra A_f(w, nu) of every grid cascade, mirrored to nu = -nu_max..nu_max."""

    def __init__(self, wmax=80.0, weight_c=0.0, smooth=SMOOTH, highpass=None, emax=EMAX):
        """smooth: Gaussian width (meV) applied to the theory rows. highpass: if set (meV), every row is divided by
        its mean over |w| <= emax and its slow background (Gaussian of that width) is removed, then 1 is added back,
        to match prep_highpass() of the data."""
        self.index = ch.theory_index()
        self.names = [r["name"] for r in self.index]
        self.label = {r["name"]: r for r in self.index}
        self.c = {}
        for r in self.index:
            c = ch.load_theory(r["name"])
            dw = c.w[1] - c.w[0]
            A = c.Af + weight_c * c.Ac
            A = gaussian_filter1d(A, smooth / dw, axis=1)
            if highpass:
                A = A / A[:, np.abs(c.w) <= emax].mean(1, keepdims=True)
                A = A - gaussian_filter1d(A, highpass / dw, axis=1) + 1.0
            sel = np.abs(c.w) <= wmax
            self.c[r["name"]] = dict(nu=np.round(c.nu, 2), A=np.ascontiguousarray(A[:, sel]), w0=float(c.w[sel][0]),
                                     dw=float(dw), numax=float(np.round(c.nu[-1], 2)))


class Matcher:
    def __init__(self, theory=None, strict_range=False):
        self.th = Theory() if theory is None else theory
        self.strict_range = strict_range

    def match(self, didv, bias, gate, level=None, beta=200.0, hyps=None, smax=None, emax=EMAX, names=None, prep_fn=None):
        """Score every grid cascade. Returns dict name -> dict(score, lse, gate=(V_cnp, dV, c_nl), shift=(dE0, gamma)).
        level: difficulty level of a pseudo-experiment (sets the prior); for real data pass hyps=(G, gtype, S, stype)
        and smax (largest |bias shift| in meV) instead. names: restrict to these cascades."""
        X, Vw = (prep if prep_fn is None else prep_fn)(didv, bias, emax)
        Xt = X - X.mean()
        xnorm = float(np.linalg.norm(Xt))
        Xt = np.ascontiguousarray(Xt.T)                     # (ng, nb)
        ng, nb = Xt.shape
        Ntot = float(ng * nb)
        gate = np.asarray(gate, float)
        G, gtype, S, stype = hypotheses(level) if hyps is None else hyps
        nu = np.array([gate_to_nu(gate, *g) for g in G])                     # (nG, ng)
        g_lo, g_hi = gate[0] - 1.0, gate[-1] + 1.0                            # neighbours dropped by the generator
        nu_lo = np.array([gate_to_nu(g_lo, *g) for g in G]) if g_lo >= -50 else None
        nu_hi = np.array([gate_to_nu(g_hi, *g) for g in G]) if g_hi <= 50 else None
        if smax is None:
            smax = (NOMINAL["dE0"] + NOMINAL["gamma"] * 4.0) * 1.3 * LEVEL_SCALE[level]
        s0 = -smax - SHIFT_STEP
        nk = int(np.ceil(2 * (smax + SHIFT_STEP) / SHIFT_STEP)) + 1
        out = {}
        cache = {}
        for name in (self.th.names if names is None else names):
            c = self.th.c[name]
            m, nrows = c["numax"], c["A"].shape[0]
            key = tuple(c["nu"])                     # some cascades miss a filling point: use the actual grid
            if key not in cache:
                I = nearest_row(c["nu"], nu)
                if self.strict_range:
                    ok = (nu.min(1) >= -m - 1e-9) & (nu.max(1) <= m + 1e-9)
                    if nu_lo is not None:
                        ok &= nu_lo < -m - 1e-9
                    if nu_hi is not None:
                        ok &= nu_hi > m + 1e-9
                else:
                    ok = np.ones(len(G), bool)
                I = np.clip(I, 0, nrows - 1)
                if not ok.any():
                    cache[key] = None
                else:
                    ilo = I[ok].min(0).astype(np.int32); ihi = I[ok].max(0).astype(np.int32)
                    Irow = I.astype(np.int32)
                    Irow[~ok, 0] = -1
                    nu_row = c["nu"]
                    K = np.rint((S[:, 0][:, None] + S[:, 1][:, None] * nu_row[None, :] - s0) / SHIFT_STEP)
                    K = np.clip(K, 0, nk - 1).astype(np.int32)
                    cache[key] = (np.ascontiguousarray(Irow), ilo, ihi, int((ihi - ilo).max()) + 1,
                                  np.ascontiguousarray(K))
            if cache[key] is None:
                out[name] = dict(score=-1.0, lse=-1e300, gate=None, shift=None, nvalid=0)
                continue
            Irow, ilo, ihi, W, K = cache[key]
            D = np.zeros(ng * W * nk)
            N2 = np.zeros(nrows * nk)
            _lib.dots_candidate(Xt, ng, nb, Vw, c["A"], nrows, c["A"].shape[1], c["w0"], c["dw"], ilo, ihi, nk, s0,
                                SHIFT_STEP, D, W, N2)
            best, lse = ctypes.c_double(), ctypes.c_double()
            bg, bh, nv = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
            _lib.search_candidate(D, ng, W, nk, ilo, N2, nrows, len(G), Irow, gtype, len(S), K, stype, Ntot, xnorm,
                                  beta, ctypes.byref(best), ctypes.byref(bg), ctypes.byref(bh), ctypes.byref(lse),
                                  ctypes.byref(nv))
            out[name] = dict(score=best.value, lse=lse.value, nvalid=nv.value,
                             gate=tuple(G[bg.value]) if bg.value >= 0 else None,
                             shift=tuple(S[bh.value]) if bh.value >= 0 else None)
        return out
