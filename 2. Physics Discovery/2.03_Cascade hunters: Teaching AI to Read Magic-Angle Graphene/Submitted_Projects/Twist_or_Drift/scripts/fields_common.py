"""Shared code of the orbital-field SHAPE study (post-seal diagnostic; no prediction depends on it).

Question. At (1.05 deg, eps 6, w0/w1 0.8), do the orbital-dependent Hartree-Fock fields (HF, HF2) bring the IPT spectrum
closer in *shape* to the conditional CT-QMC reference than the averaged Hartree field (LMF), beyond what a change of
reset timing (filling axis) or of the energy origin (rigid shift) can do? Protocol: results/fields_shape/PREREG_SHAPE.md.

Conventions. Energies in meV, fillings in electrons per moire cell from charge neutrality (0 <= nu <= 3.5). Total spectrum
= A_f + kappa * A_c (kappa = 1). Cost = total variation (TV) between unit-area spectra on |w| <= 40 meV after 1.5 meV
Gaussian smoothing. Every energy shift is an integer number of native 0.25 meV samples (exact translation: no energy
interpolation is ever applied to a solver spectrum). All inputs are explicit: `--runs DIR` holds one folder per solver
run (`<SCHEME>_T<116|464>/{spectrum.npz,convergence.csv}`, see fields_collect.py) and `--data DIR` (or the environment
variable CASCADE_HUNTERS_DATA) is the challenge data folder with theory/qmc.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/fields_shape"
SCHEMES = ("LMF", "HF", "HF2")
T_TRAIN, T_TEST = 11.6, 46.4
QMC_FILES = {11.6: ("cascade_plot_2", "aw_tot.dat"), 46.4: ("cascade_plot_6", "Aw_tot.dat")}
DW = 0.25                 # native energy step of the solver runs, meV
WPROC = 250.0             # processing window, meV
TARGETS = np.round(np.arange(0.0, 3.5 + 1e-9, 0.1), 1)
MAX_GAP = 0.2             # largest gap between converged rows across which a warped source may be interpolated
QMC_MAX_GAP = 0.1         # largest gap between CT-QMC occupations across which a target may be interpolated
Q_GRID = np.round(np.arange(0.05, 0.95 + 1e-9, 0.05), 3)
Q1_BOUNDS, Q2_BOUNDS, DQ_MIN = (0.05, 0.60), (0.40, 0.95), 0.05
Q_IDENTITY = (0.25, 0.75)
SHIFT_MAX = 10.0          # meV
DEFAULT = dict(kappa=1.0, half=40.0, smooth=1.5, shift_max=SHIFT_MAX)
G_MATERIAL, G_NEGLIGIBLE, MIN_ROWS = 0.02, 0.01, 24
BOOT_SEED, BOOT_N, BOOT_BLOCK = 20262001, 2000, 5


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_name(scheme, T):
    return f"{scheme}_T{int(round(T * 10)):03d}"


def parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--runs", default=str(OUT / "inputs"), help="folder with <SCHEME>_T<116|464> run folders")
    p.add_argument("--data", default=os.environ.get("CASCADE_HUNTERS_DATA"), help="challenge data folder")
    return p


# ---------------------------------------------------------------- loading
def load_run(runs, scheme, T):
    """One solver run: converged rows only, with the solver's actual occupation as the filling coordinate."""
    d = Path(runs) / run_name(scheme, T)
    with np.load(d / "spectrum.npz") as z:
        nu_nom, w, Af, Ac = (np.asarray(z[k], float) for k in ("nu", "w", "Af", "Ac"))
    conv = {round(float(r["nu"]), 3): r for r in csv.DictReader(open(d / "convergence.csv", newline=""))}
    assert all(conv[round(v, 3)]["converged"] == "True" for v in nu_nom), "spectrum.npz holds an unconverged row"
    occ = np.array([float(conv[round(v, 3)]["solver_nu"]) for v in nu_nom])
    assert np.all(np.diff(occ) > 0) and np.allclose(np.diff(w), DW)
    return dict(scheme=scheme, T=T, nu_nom=nu_nom, nu=occ, w=w, Af=Af, Ac=Ac,
                not_converged=sorted(v for v, r in conv.items() if r["converged"] != "True"))


def load_qmc(data, T):
    """CT-QMC total local spectrum: (nu, w, A[n_nu, n_w]). Rows are sorted together with their spectra (the raw file
    is not ordered in occupation: sorting the occupations alone would attach spectra to the wrong rows)."""
    if data is None:
        raise SystemExit("set --data or CASCADE_HUNTERS_DATA to the challenge data folder")
    folder, fname = QMC_FILES[T]
    d = np.loadtxt(Path(data) / "theory/qmc" / folder / fname)
    d = d[np.lexsort((d[:, 1], d[:, 0]))]
    occ, start, count = np.unique(d[:, 0], return_index=True, return_counts=True)
    w = d[start[0]:start[0] + count[0], 1].copy()
    A = np.empty((len(occ), len(w)))
    for i, (s, c) in enumerate(zip(start, count)):
        assert c == len(w) and np.array_equal(d[s:s + c, 1], w), "CT-QMC block on a different energy axis"
        A[i] = d[s:s + c, 2]
    return occ - 12.0, w, A


def interp_rows(nu_src, A, nu_new, max_gap=None):
    """Linear interpolation of rows in filling; forbidden rows (outside the table, or across a gap > max_gap) are NaN."""
    nu_new = np.atleast_1d(np.asarray(nu_new, float))
    j = np.clip(np.searchsorted(nu_src, nu_new, side="right") - 1, 0, len(nu_src) - 2)
    lo, hi = nu_src[j], nu_src[j + 1]
    t = (nu_new - lo) / (hi - lo)
    out = (1 - t)[:, None] * A[j] + t[:, None] * A[j + 1]
    on_row = (np.abs(nu_new - lo) < 2e-3) | (np.abs(nu_new - hi) < 2e-3)
    bad = (nu_new < nu_src[0] - 2e-3) | (nu_new > nu_src[-1] + 2e-3)
    if max_gap is not None:
        bad |= ~on_row & (hi - lo > max_gap + 1e-6)
    out[bad] = np.nan
    return out


class Grid:
    """Evaluation window |w| <= half on the native lattice plus the margin needed for lattice shifts."""

    def __init__(self, half=40.0, shift_max=SHIFT_MAX, extra=100.0):
        self.half, self.kmax = half, int(round(shift_max / DW))
        self.n = int(round(2 * half / DW)) + 1
        self.E = (np.arange(self.n) - (self.n - 1) // 2) * DW
        self.pad = self.kmax + int(round(extra / DW))
        self.Epad = (np.arange(self.n + 2 * self.pad) - (self.n - 1) // 2 - self.pad) * DW
        self.shifts = np.arange(-self.kmax, self.kmax + 1) * DW

    def gather(self, rows, K):
        """(n_s, n_rows, n_E): unit-area windows of the padded rows after shifts of K[s, r] lattice steps (K > 0 moves
        spectral weight to higher energy). Exact translation: samples are re-indexed, never interpolated."""
        K = np.atleast_2d(np.asarray(K, int))
        assert np.abs(K).max() <= self.pad
        v = np.lib.stride_tricks.sliding_window_view(rows, self.n, axis=1)       # v[r, s] = rows[r, s:s + n]
        P = v[np.arange(rows.shape[0])[None, :], self.pad - K]
        return P / np.trapezoid(P, dx=DW, axis=2)[..., None]

    def window(self, rows, k=0):
        """Unit-area rows on E after a shift of k lattice steps (scalar or one per row)."""
        return self.gather(rows, np.broadcast_to(np.asarray(k, int), rows.shape[:1])[None, :])[0]

    def all_shifts(self, rows):
        """(n_shift, n_rows, n_E): every lattice shift in [-kmax, kmax] of every row."""
        ks = np.arange(-self.kmax, self.kmax + 1)
        return self.gather(rows, np.broadcast_to(ks[:, None], (len(ks), rows.shape[0])))


def tv(P, Q):
    """Total variation between unit-area rows (0 identical, 1 disjoint); broadcasts over leading axes."""
    return 0.5 * np.trapezoid(np.abs(P - Q), dx=DW, axis=-1)


def w1(P, Q):
    """Wasserstein-1 distance (meV) between unit-area rows on the window."""
    return np.trapezoid(np.abs(np.cumsum(P - Q, axis=-1) * DW), dx=DW, axis=-1)


METRICS = {"tv": tv, "w1": w1}


class Source:
    """Smoothed total spectrum of one solver run on the padded evaluation grid, row access by filling."""

    def __init__(self, run, grid, kappa=1.0, smooth=1.5, rows=None):
        self.scheme, self.T, self.nu, self.grid = run["scheme"], run["T"], run["nu"], grid
        if rows is None:
            A = run["Af"] + kappa * run["Ac"]
            if smooth > 0:
                A = gaussian_filter1d(A, smooth / DW, axis=-1, mode="nearest")
            i0 = int(np.argmin(np.abs(run["w"] - grid.Epad[0])))
            assert abs(run["w"][i0] - grid.Epad[0]) < 1e-9 and i0 + len(grid.Epad) <= len(run["w"])
            rows = np.clip(A[:, i0:i0 + len(grid.Epad)], 0.0, None)
        self.rows = rows

    def has_row(self, targets, tol=2e-3):
        return np.abs(self.nu[None, :] - np.atleast_1d(targets)[:, None]).min(axis=1) < tol

    def at(self, targets, q=None, nearest=False):
        """Padded rows at warp(targets, q). A warped source that cannot be interpolated (gap rule) falls back to the
        unwarped target and is flagged. nearest=True takes the closest converged row instead of interpolating."""
        t = np.atleast_1d(np.asarray(targets, float))
        s = warp(t, q)
        if nearest and q is not None:
            s = self.nu[np.argmin(np.abs(self.nu[None, :] - s[:, None]), axis=1)]
        rows = interp_rows(self.nu, self.rows, s, MAX_GAP)
        fb = ~np.isfinite(rows).all(axis=1)
        if fb.any():
            rows[fb] = interp_rows(self.nu, self.rows, t[fb], MAX_GAP)
        return rows, fb

    def derived(self, scheme, rows):
        """A synthetic source on the same fillings (controls)."""
        s = Source.__new__(Source)
        s.scheme, s.T, s.nu, s.grid, s.rows = scheme, self.T, self.nu, self.grid, rows
        return s


def qmc_padded(data, T, targets, grid, smooth=1.5):
    """CT-QMC rows at the target fillings on the padded grid (smoothed on their own axis, then sampled linearly)."""
    nu, w, A = load_qmc(data, T)
    rows = interp_rows(nu, A, targets, QMC_MAX_GAP)
    S = gaussian_filter1d(rows, smooth / (w[1] - w[0]), axis=-1, mode="nearest") if smooth > 0 else rows
    return np.clip(np.array([np.interp(grid.Epad, w, r) for r in S]), 0.0, None)


def qmc_support(data, T, targets=TARGETS):
    nu, _, A = load_qmc(data, T)
    return np.isfinite(interp_rows(nu, A[:, :2], targets, QMC_MAX_GAP)).all(axis=1)


# ---------------------------------------------------------------- displacement maps
def warp(nu, q):
    """Reset-timing warp of the fractional filling: piecewise linear through (0,0), (.25,q1), (.75,q2), (1,1). The
    mapped spectrum at filling nu is the source spectrum at warp(nu). Integers are fixed points."""
    nu = np.asarray(nu, float)
    if q is None:
        return nu
    n = np.floor(nu + 1e-9)
    return n + np.interp(nu - n, [0.0, 0.25, 0.75, 1.0], [0.0, q[0], q[1], 1.0])


def q_candidates():
    return [(a, b) for a in Q_GRID for b in Q_GRID
            if Q1_BOUNDS[0] - 1e-9 <= a <= Q1_BOUNDS[1] + 1e-9 and Q2_BOUNDS[0] - 1e-9 <= b <= Q2_BOUNDS[1] + 1e-9
            and b - a >= DQ_MIN - 1e-9]


FAMILIES = {  # name: (reset-timing warp?, origin shift: none / const / saw, nearest-row timing?)
    "none": (False, "none", False), "shift": (False, "const", False), "warp": (True, "none", False),
    "warp+shift": (True, "const", False), "warp+saw": (True, "saw", False), "warpnn+shift": (True, "const", True)}
SAW_SLOPES = np.arange(-8.0, 8.0 + 1e-9, 2.0)     # meV per unit of fractional filling


def row_shift_steps(targets, d0, d1, grid):
    """Lattice steps of the row shifts d0 + d1 * (frac(nu) - 1/2), rounded to the native lattice and clipped."""
    f = np.asarray(targets) - np.floor(np.asarray(targets) + 1e-9)
    return np.clip(np.rint((d0 + d1 * (f - 0.5)) / DW).astype(int), -grid.kmax, grid.kmax)


def apply_map(src, targets, m):
    """Unit-area window rows of `src` under the map m = dict(q, d0, d1, family). Returns (rows, fallback flags)."""
    rows, fb = src.at(targets, m.get("q"), FAMILIES[m.get("family", "warp+shift")][2])
    return src.grid.window(rows, row_shift_steps(targets, m.get("d0", 0.0), m.get("d1", 0.0), src.grid)), fb


def fit_map(src, targets, Qwin, family="warp+shift", metric="tv"):
    """Exhaustive search of the registered parameter lattice for the map minimising the mean cost between the mapped
    source and the target rows Qwin (unit area on the window). Deterministic; ties go to the map closest to identity."""
    has_warp, shift_kind, nearest = FAMILIES[family]
    g, dist = src.grid, METRICS[metric]
    ks = np.arange(-g.kmax, g.kmax + 1)
    par = {"none": [(0.0, 0.0)], "const": [(float(k * DW), 0.0) for k in ks],
           "saw": [(float(k * DW), float(d1)) for d1 in SAW_SLOPES for k in ks[::2]]}[shift_kind]
    K = np.array([row_shift_steps(targets, d0, d1, g) for d0, d1 in par])
    best = None
    for q in (q_candidates() if has_warp else [None]):
        rows, fb = src.at(targets, q, nearest)
        c = dist(g.gather(rows, K), Qwin[None]).mean(axis=1)
        qq = Q_IDENTITY if q is None else q
        dq = abs(qq[0] - Q_IDENTITY[0]) + abs(qq[1] - Q_IDENTITY[1])
        for i in np.flatnonzero(c <= c.min() + 1e-12):
            key = (round(float(c[i]), 12), abs(par[i][0]) + abs(par[i][1]), dq)
            if best is None or key < best[0]:
                best = (key, dict(q=None if q is None else [float(q[0]), float(q[1])], d0=par[i][0], d1=par[i][1],
                                  cost=float(c[i]), n_fallback=int(fb.sum())))
    m = best[1]
    m["family"] = family
    qb = m["q"] is not None and (min(abs(m["q"][0] - b) for b in Q1_BOUNDS) < 1e-9
                                 or min(abs(m["q"][1] - b) for b in Q2_BOUNDS) < 1e-9)
    m["at_bound"] = bool(qb or (shift_kind != "none" and abs(m["d0"]) >= g.kmax * DW - 1e-9))
    return m


def profile_shift(src_rows, Qwin, grid, metric="tv", offset=0):
    """Row-wise translation profile: (min over lattice shifts of the cost, minimising shift in meV) per row. The shift
    range is [-kmax, kmax] + offset lattice steps (offset is used by the invariance control only)."""
    ks = np.arange(-grid.kmax, grid.kmax + 1) + offset
    c = METRICS[metric](grid.gather(src_rows, np.broadcast_to(ks[:, None], (len(ks), src_rows.shape[0]))), Qwin[None])
    i = np.argmin(c, axis=0)
    return c[i, np.arange(c.shape[1])], ks[i] * DW


def self_centre(rows, grid, half_c=60.0, cap=50.0):
    """Lattice offset c of each row such that the weighted median of the row within [c - half_c, c + half_c] is c.
    The iteration starts at the row maximum and, if it enters a cycle, takes the lowest point of the cycle, so the
    anchor moves rigidly with the spectrum (translation-equivariant). Offsets are clipped to +-cap meV."""
    h, mid = int(round(half_c / DW)), grid.pad + (grid.n - 1) // 2
    out = np.zeros(len(rows), int)
    for r, row in enumerate(rows):
        c, seen = int(np.argmax(row)), []
        while c not in seen:
            seen.append(c)
            lo, hi = max(c - h, 0), min(c + h + 1, len(row))
            F = np.cumsum(row[lo:hi])
            c = lo + int(np.searchsorted(F, 0.5 * F[-1]))
        out[r] = min(seen[seen.index(c):]) - mid
    return np.clip(out, -int(round(cap / DW)), int(round(cap / DW)))


# ---------------------------------------------------------------- summaries
def blocks_of(targets):
    """Integer-interval block of each target: 0: [0,1), 1: [1,2), 2: [2,3), 3: [3,3.5]."""
    return np.floor(np.asarray(targets) + 1e-9).astype(int)


def summarize_diff(d, targets):
    """Mean of a per-row difference with block means, leave-one-block-out range and a moving-block bootstrap interval
    (descriptive only: rows of one cascade are dependent and there is a single material)."""
    d = np.asarray(d, float)
    b = blocks_of(targets)
    blk = {int(k): float(d[b == k].mean()) for k in np.unique(b)}
    loo = [float(d[b != k].mean()) for k in np.unique(b)]
    rng = np.random.default_rng(BOOT_SEED)
    n, L = len(d), BOOT_BLOCK
    starts = rng.integers(0, n, size=(BOOT_N, int(np.ceil(n / L))))
    idx = ((starts[:, :, None] + np.arange(L)[None, None, :]) % n).reshape(BOOT_N, -1)[:, :n]
    bm = d[idx].mean(axis=1)
    return dict(mean=float(d.mean()), blocks=blk, blocks_positive=int(sum(v > 0 for v in blk.values())),
                n_blocks=len(blk), leave_one_block_out=[min(loo), max(loo)], rows_positive=int((d > 0).sum()),
                n_rows=int(len(d)), block_bootstrap_95=[float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))])


def dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")


# ---------------------------------------------------------------- the analysis
VERDICTS = ("SHAPE GAIN", "SHAPE LOSS", "NO SHAPE GAIN BEYOND DISPLACEMENT", "INCONCLUSIVE", "INSUFFICIENT SUPPORT")


def verdict(test):
    """Registered rule (PREREG_SHAPE.md, Section 5) on the three primary benefits at the test temperature."""
    prim = [test[k] for k in ("cal", "shape", "prof")]
    means = np.array([p["mean"] for p in prim])
    if np.all(means >= G_MATERIAL) and all(p["blocks_positive"] >= p["n_blocks"] - 1 for p in prim):
        return "SHAPE GAIN"
    if np.all(means <= -G_MATERIAL):
        return "SHAPE LOSS"
    if test["shape"]["mean"] < G_NEGLIGIBLE:
        return "NO SHAPE GAIN BEYOND DISPLACEMENT"
    return "INCONCLUSIVE"


def analyse(src, Qpad, targets, family="warp+shift", metric="tv", base="LMF", oracle=True):
    """src: {scheme: {T: Source}}; Qpad: {T: padded CT-QMC rows at the targets}. Every scheme other than `base` is
    compared with `base` by the registered estimands (PREREG_SHAPE.md, Section 4). Returns a JSON-ready dict."""
    targets = np.asarray(targets, float)
    g, dist = src[base][T_TRAIN].grid, METRICS[metric]
    Qw = {T: g.window(Qpad[T]) for T in Qpad}
    cQ = {T: self_centre(Qpad[T], g) for T in Qpad}
    rows0, P0, c = {}, {}, {}
    for S in src:
        for T in (T_TRAIN, T_TEST):
            r, fb = src[S][T].at(targets)
            assert np.isfinite(r).all() and not fb.any(), "a target row is missing: fix the row set"
            rows0[S, T], P0[S, T] = r, g.window(r)
            c["c0", S, T] = dist(P0[S, T], Qw[T])
            c["c1", S, T], c["sh", S, T] = profile_shift(r, Qw[T], g, metric)
            c["c2", S, T] = dist(g.window(r, -self_centre(r, g)), g.window(Qpad[T], -cQ[T]))
        k_train = np.rint(c["sh", S, T_TRAIN] / DW).astype(int)
        c["c1T", S, T_TEST] = dist(g.window(rows0[S, T_TEST], k_train), Qw[T_TEST])
    maps = {}
    for S in src:                                                   # A: maps learned on the training temperature only
        m = fit_map(src[S][T_TRAIN], targets, Qw[T_TRAIN], family, metric)
        P, fb = apply_map(src[S][T_TEST], targets, m)
        m["n_fallback_test"] = int(fb.sum())
        c["cA", S, T_TEST] = dist(P, Qw[T_TEST])
        c["cA", S, T_TRAIN] = dist(apply_map(src[S][T_TRAIN], targets, m)[0], Qw[T_TRAIN])
        maps[S] = {"A": m}
        if oracle:                                                  # leaky upper bound, never used in a verdict
            mo = fit_map(src[S][T_TEST], targets, Qw[T_TEST], family, metric)
            c["cAo", S, T_TEST] = dist(apply_map(src[S][T_TEST], targets, mo)[0], Qw[T_TEST])
            maps[S]["A_oracle_leaky"] = mo
    for S in src:                                                   # B: reference-free displacement surrogates
        if S == base:
            continue
        for T in (T_TRAIN, T_TEST):
            m = fit_map(src[base][T], targets, P0[S, T], family, metric)
            D = apply_map(src[base][T], targets, m)[0]
            c["cD", S, T] = dist(D, Qw[T])
            m["scheme_distance"] = float(dist(P0[base, T], P0[S, T]).mean())
            m["residual_distance"] = float(dist(D, P0[S, T]).mean())
            maps[S][f"B_{T}"] = m
        c["cDT", S, T_TEST] = dist(apply_map(src[base][T_TEST], targets, maps[S][f"B_{T_TRAIN}"])[0], Qw[T_TEST])
    out = {"targets": targets.tolist(), "family": family, "metric": metric, "n_rows": int(len(targets)),
           "window_meV": g.half, "maps": maps, "schemes": {}, "rows": {}, "cost": {}}
    for (k, S, T), v in c.items():
        out["rows"].setdefault(k, {}).setdefault(S, {})[str(T)] = np.asarray(v).tolist()
        if k != "sh":
            out["cost"].setdefault(k, {}).setdefault(S, {})[str(T)] = float(np.mean(v))
    for S in src:
        if S == base:
            continue
        res = {}
        for T in (T_TRAIN, T_TEST):
            b = {"anch": c["c0", base, T] - c["c0", S, T], "disp": c["c0", base, T] - c["cD", S, T],
                 "shape": c["cD", S, T] - c["c0", S, T], "prof": c["c1", base, T] - c["c1", S, T],
                 "self": c["c2", base, T] - c["c2", S, T], "cal": c["cA", base, T] - c["cA", S, T],
                 "ctrl": c["cA", base, T] - c["c0", S, T]}
            if T == T_TEST:
                b["prof_transfer"] = c["c1T", base, T] - c["c1T", S, T]
                b["disp_transfer"] = c["c0", base, T] - c["cDT", S, T]
                b["shape_transfer"] = c["cDT", S, T] - c["c0", S, T]
                if oracle:
                    b["cal_oracle_leaky"] = c["cAo", base, T] - c["cAo", S, T]
            res[str(T)] = {k: summarize_diff(v, targets) for k, v in b.items()}
        res["verdict"] = verdict(res[str(T_TEST)]) if len(targets) >= MIN_ROWS else "INSUFFICIENT SUPPORT"
        res["verdict_training_temperature_in_sample"] = verdict(res[str(T_TRAIN)])
        out["schemes"][S] = res
    return out


def build(runs, data, schemes, kappa=1.0, half=40.0, smooth=1.5, shift_max=SHIFT_MAX, rows="strict", preview=False):
    """Sources, padded reference rows and the common row set for the given processing choices. preview=True never
    opens an orbital-field run at the test temperature: the 11.6 K runs and reference stand in for 46.4 K (code-path
    and training-temperature check before the protocol stamp); the LMF 46.4 K run still restricts the row set."""
    g = Grid(half, shift_max)
    Tq = {T_TRAIN: T_TRAIN, T_TEST: T_TRAIN if preview else T_TEST}
    src = {S: {T: Source(load_run(runs, S, Tq[T]), g, kappa, smooth) for T in (T_TRAIN, T_TEST)} for S in schemes}
    ok = qmc_support(data, T_TRAIN) & qmc_support(data, T_TEST)
    if preview and "LMF" in schemes:
        ok &= Source(load_run(runs, "LMF", T_TEST), g, kappa, smooth).has_row(TARGETS)
    for S in schemes:
        for T in (T_TRAIN, T_TEST):
            ok &= src[S][T].has_row(TARGETS) if rows == "strict" else np.isfinite(src[S][T].at(TARGETS)[0]).all(axis=1)
    targets = TARGETS[ok]
    Qpad = {T: qmc_padded(data, Tq[T], targets, g, smooth) for T in (T_TRAIN, T_TEST)}
    return src, Qpad, targets
