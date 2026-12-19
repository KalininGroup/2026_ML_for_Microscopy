"""Hidden Markov model of the bond count along a track (07 § 3, § 4, § 14), in Numba.

Hidden state: k ∈ 1…N at every observed position. Transitions between consecutive positions
d frames apart: P(d·dt) of the chain with killing (``generator.build_tables``). Emission on the
**step** between positions i−1 and i (both axes):

    p(r² | a, b) = exp(−r² / (2 v_ab)) / (2π v_ab),   v_ab = 2 s D̄_ab(d) d·dt + 2 σ²

with s the particle's mobility scale (per track), D̄_ab the bridge mean of D(k) and σ² the
positional noise per axis (µm²). Start vector π0 at the first position; end vector β_R after the
last one (R = frames of the movie left after it; R = 0 is a censored track).

Scaled forward and forward–backward per track. Pairs (a, b) with P[d, a, b] below ``P_FLOOR``
times the largest entry of row a are skipped (their mass is checked in the tests). Exponents are
shifted per step by the smallest r²/(2v) of the active pairs, so outliers cannot underflow.

The likelihood of a movie is the sum of the per-track log-likelihoods; tracks are independent
given the movie parameters and their own scale s.

LPS depletion (WP5, 07 § 6): the tables may carry a leading level axis (one table per value of
c(t)); every step then uses the level of its time bin, the start vector the level of the landing
and the end vector the level of the last position (``StepLevels``). Constant tables are the
one-level case and give exactly the WP3 results.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from numba import njit

from .generator import R_MAX
from .prep import MovieSteps

P_FLOOR = 1e-12


@njit(cache=True)
def _fill_pairs(s, sigma2, P, Dbar, dt_s, p_floor, lo, hi, W, K):
    """W = P / (2π v) (0 where skipped) and K = 1 / (2v) for levels lo…hi, every Δframe ≥ 1,
    one scale s. Arrays are (level, Δframe, a, b)."""
    n_d = P.shape[1]
    N = P.shape[2]
    for lv in range(lo, hi + 1):
        for d in range(1, n_d):
            for a in range(N):
                rmax = 0.0
                for b in range(N):
                    if P[lv, d, a, b] > rmax:
                        rmax = P[lv, d, a, b]
                for b in range(N):
                    v = 2.0 * s * Dbar[lv, d, a, b] * d * dt_s + 2.0 * sigma2
                    K[lv, d, a, b] = 0.5 / v
                    if P[lv, d, a, b] > p_floor * rmax:
                        W[lv, d, a, b] = P[lv, d, a, b] / (2.0 * np.pi * v)
                    else:
                        W[lv, d, a, b] = 0.0


@njit(cache=True)
def _step(alpha, W, K, d, r2, N, out):
    """out[b] = Σ_a alpha[a] W[d,a,b] exp(−r² K[d,a,b] + shift); returns (Σ out, shift)."""
    emin = np.inf
    for a in range(N):
        if alpha[a] <= 0.0:
            continue
        for b in range(N):
            if W[d, a, b] > 0.0:
                e = r2 * K[d, a, b]
                if e < emin:
                    emin = e
    c = 0.0
    for b in range(N):
        out[b] = 0.0
    for a in range(N):
        if alpha[a] <= 0.0:
            continue
        for b in range(N):
            w = W[d, a, b]
            if w > 0.0:
                out[b] += alpha[a] * w * np.exp(emin - r2 * K[d, a, b])
    for b in range(N):
        c += out[b]
    return c, emin


@njit(cache=True)
def _level_range(lev, p0, p1, l_start, l_end):
    lo = min(l_start, l_end)
    hi = max(l_start, l_end)
    for p in range(p0 + 1, p1):
        if lev[p] < lo:
            lo = lev[p]
        if lev[p] > hi:
            hi = lev[p]
    return lo, hi


@njit(cache=True)
def _forward_tracks(track_start, dframe, r2, lev, lev_start, lev_end, s_track, r_end, P, Dbar,
                    dt_s, sigma2, pi0, beta_end, p_floor):
    """Log-likelihood of every track at its own scale s (no backward pass)."""
    T = track_start.size - 1
    N = pi0.shape[1]
    ll = np.zeros(T)
    alpha = np.empty(N)
    new = np.empty(N)
    W = np.zeros(P.shape)
    K = np.zeros(P.shape)
    for t in range(T):
        p0 = track_start[t]
        p1 = track_start[t + 1]
        lo, hi = _level_range(lev, p0, p1, lev_start[t], lev_end[t])
        _fill_pairs(s_track[t], sigma2, P, Dbar, dt_s, p_floor, lo, hi, W, K)
        for a in range(N):
            alpha[a] = pi0[lev_start[t], a]
        acc = 0.0
        for p in range(p0 + 1, p1):
            lv = lev[p]
            c, emin = _step(alpha, W[lv], K[lv], dframe[p], r2[p], N, new)
            acc += np.log(c) - emin
            for b in range(N):
                alpha[b] = new[b] / c
        z = 0.0
        for a in range(N):
            z += alpha[a] * beta_end[lev_end[t], r_end[t], a]
        ll[t] = acc + np.log(z)
    return ll


@njit(cache=True)
def _posterior_tracks(track_start, dframe, r2, lev, lev_start, lev_end, s_track, w_track, r_end,
                      P, Dbar, dt_s, sigma2, pi0, beta_end, p_floor, gamma_out):
    """Add w_track[t] · P(k at each position | track, s_track[t]) to gamma_out (n_pos × N).

    Returns the per-track log-likelihoods.
    """
    T = track_start.size - 1
    N = pi0.shape[1]
    ll = np.zeros(T)
    new = np.empty(N)
    W = np.zeros(P.shape)
    K = np.zeros(P.shape)
    for t in range(T):
        p0 = track_start[t]
        L = track_start[t + 1] - p0
        lo, hi = _level_range(lev, p0, p0 + L, lev_start[t], lev_end[t])
        _fill_pairs(s_track[t], sigma2, P, Dbar, dt_s, p_floor, lo, hi, W, K)
        alpha = np.empty((L, N))
        cs = np.ones(L)
        shift = np.zeros(L)
        for a in range(N):
            alpha[0, a] = pi0[lev_start[t], a]
        acc = 0.0
        for i in range(1, L):
            lv = lev[p0 + i]
            c, emin = _step(alpha[i - 1], W[lv], K[lv], dframe[p0 + i], r2[p0 + i], N, new)
            cs[i] = c
            shift[i] = emin
            acc += np.log(c) - emin
            for b in range(N):
                alpha[i, b] = new[b] / c
        z = 0.0
        for a in range(N):
            z += alpha[L - 1, a] * beta_end[lev_end[t], r_end[t], a]
        ll[t] = acc + np.log(z)
        if w_track[t] == 0.0:
            continue
        # backward: bh_{L-1} = β_end / z;  bh_{i-1}[a] = Σ_b W'[a,b] bh_i[b] / c_i
        bh = np.empty(N)
        for a in range(N):
            bh[a] = beta_end[lev_end[t], r_end[t], a] / z
        wt = w_track[t]
        for a in range(N):
            gamma_out[p0 + L - 1, a] += wt * alpha[L - 1, a] * bh[a]
        prev = np.empty(N)
        for i in range(L - 1, 0, -1):
            d = dframe[p0 + i]
            rr = r2[p0 + i]
            lv = lev[p0 + i]
            for a in range(N):
                acc_a = 0.0
                for b in range(N):
                    w = W[lv, d, a, b]
                    if w > 0.0:
                        acc_a += w * np.exp(shift[i] - rr * K[lv, d, a, b]) * bh[b]
                prev[a] = acc_a / cs[i]
            for a in range(N):
                bh[a] = prev[a]
                gamma_out[p0 + i - 1, a] += wt * alpha[i - 1, a] * bh[a]
    return ll


@dataclass
class StepLevels:
    """Which table level (c level, WP5) each part of a track uses.

    ``pos_level`` (per position): for a step, the level of the step ending at that position;
    the value at a track's first position is not used. ``start_level`` / ``end_level`` (per
    track): levels of the start vector (landing) and of the end vector.
    """

    pos_level: np.ndarray
    start_level: np.ndarray
    end_level: np.ndarray


def end_index(steps: MovieSteps) -> np.ndarray:
    """Row of ``beta_end`` per track: 0 if censored, else min(frames left, R_MAX)."""
    r = np.where(steps.censored, 0, np.minimum(steps.frames_after_end, R_MAX))
    if np.any(r[~steps.censored] < 1):
        raise ValueError("a non-censored track with no frame left after it")
    return r.astype(np.int64)


def _arrays(steps: MovieSteps, tables, levels: StepLevels | None):
    """Contiguous inputs of the kernels; constant tables (3-D P) become one level."""
    ts = np.ascontiguousarray(steps.track_start, np.int64)
    df = np.ascontiguousarray(steps.dframe, np.int64)
    r2 = np.ascontiguousarray(steps.r2_um2, np.float64)
    re = end_index(steps)
    if tables.P.ndim == 3:
        P, Db, pi0, be = tables.P[None], tables.Dbar[None], tables.pi0[None], tables.beta_end[None]
    else:
        P, Db, pi0, be = tables.P, tables.Dbar, tables.pi0, tables.beta_end
    n_lev = P.shape[0]
    if levels is None:
        lev = np.zeros(df.size, np.int64)
        l0 = np.zeros(ts.size - 1, np.int64)
        l1 = np.zeros(ts.size - 1, np.int64)
    else:
        lev = np.ascontiguousarray(levels.pos_level, np.int64)
        l0 = np.ascontiguousarray(levels.start_level, np.int64)
        l1 = np.ascontiguousarray(levels.end_level, np.int64)
        hi = max(int(lev.max(initial=0)), int(l0.max(initial=0)), int(l1.max(initial=0)))
        lo = min(int(lev.min(initial=0)), int(l0.min(initial=0)), int(l1.min(initial=0)))
        if hi >= n_lev or lo < 0:
            raise ValueError("a step level outside the tables")
    if df.max() >= P.shape[1]:
        raise ValueError("tables do not cover the largest Δframe of the movie")
    return (ts, df, r2, lev, l0, l1, re, np.ascontiguousarray(P), np.ascontiguousarray(Db),
            np.ascontiguousarray(pi0), np.ascontiguousarray(be))


def track_loglik(steps: MovieSteps, tables, s_track: np.ndarray, sigma2_um2: float,
                 p_floor: float = P_FLOOR, levels: StepLevels | None = None) -> np.ndarray:
    """Per-track log-likelihood (natural log) at the given per-track mobility scales.

    ``tables``: a ``MovieTables`` (constant c) or a ``LeveledTables`` with ``levels`` saying
    which level each step uses (WP5)."""
    ts, df, r2, lev, l0, l1, re, P, Db, pi0, be = _arrays(steps, tables, levels)
    return _forward_tracks(ts, df, r2, lev, l0, l1, np.ascontiguousarray(s_track, np.float64),
                           re, P, Db, tables.dt_s, float(sigma2_um2), pi0, be, p_floor)


def accumulate_posterior(steps: MovieSteps, tables, s_track: np.ndarray, w_track: np.ndarray,
                         sigma2_um2: float, gamma_out: np.ndarray, p_floor: float = P_FLOOR,
                         levels: StepLevels | None = None) -> np.ndarray:
    """gamma_out += w_track · posterior of k per position (n_positions × N); returns ll."""
    ts, df, r2, lev, l0, l1, re, P, Db, pi0, be = _arrays(steps, tables, levels)
    return _posterior_tracks(ts, df, r2, lev, l0, l1, np.ascontiguousarray(s_track, np.float64),
                             np.ascontiguousarray(w_track, np.float64), re, P, Db, tables.dt_s,
                             float(sigma2_um2), pi0, be, p_floor, gamma_out)


def brute_force(dframe: np.ndarray, r2: np.ndarray, r_end: int, s: float, tables,
                sigma2_um2: float, pos_level: np.ndarray | None = None, start_level: int = 0,
                end_level: int = 0) -> tuple[float, np.ndarray]:
    """Reference for the tests: enumerate every path of one short track.

    Returns (log-likelihood, posterior of k per position).
    """
    if tables.P.ndim == 3:
        P, Db, pi0, be = tables.P[None], tables.Dbar[None], tables.pi0[None], tables.beta_end[None]
    else:
        P, Db, pi0, be = tables.P, tables.Dbar, tables.pi0, tables.beta_end
    lev = np.zeros(len(dframe), int) if pos_level is None else np.asarray(pos_level)
    N = tables.n_sites
    L = len(dframe)
    tot = 0.0
    marg = np.zeros((L, N))
    for path in itertools.product(range(N), repeat=L):
        w = pi0[start_level, path[0]]
        for i in range(1, L):
            a, b, d, lv = path[i - 1], path[i], int(dframe[i]), int(lev[i])
            v = 2.0 * s * Db[lv, d, a, b] * d * tables.dt_s + 2.0 * sigma2_um2
            w *= P[lv, d, a, b] * np.exp(-r2[i] / (2 * v)) / (2 * np.pi * v)
        w *= be[end_level, r_end, path[-1]]
        tot += w
        for i, k in enumerate(path):
            marg[i, k] += w
    return float(np.log(tot)), marg / tot
