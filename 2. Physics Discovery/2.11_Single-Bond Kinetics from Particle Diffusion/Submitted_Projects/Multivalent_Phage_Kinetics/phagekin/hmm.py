"""Batched hidden-Markov inference of bond number k = 1..N from trajectories (Stage 3).

Two models share one forward-backward / Viterbi engine (vectorised across tracks, loop over time):

CT-HMM (physical)
    generator  Q_b[k,k+1] = u_b (N-k),  Q_b[k,k-1] = kloss k,  Q_b[1,0] = kloss (leak to the absorbing
               detached state, so P is sub-stochastic and survival is informative). u_b = kon c(t_b) is
               free in each movie-time bin b, so c_up(t) = u_b / u_0 falls out of the fit (Stage 6).
    transition P(dt, b) = expm(Q_b dt) for the actual frame gap.
    emission   (dx,dy) | k_{t-1}=i, k_t=j ~ N(0, v_ij I),  v_ij = (D_i + D_j) dt + 2 sigma^2,
               D_k = A/(k + delta)        (Stage 2 mobility law; A = D_anchor).
    first obs  arrival at a uniform time inside the previous frame interval with k=1, then evolved:
               pi0 = mean_u e_1 expm(Q u dt), mixed with a 1e-3 floor (strong, not deterministic).
               Tracks already present at frame 0 get a flat prior.
    track end  right-censored (within END_TOL frames of the movie end): factor 1.
               otherwise detachment before the next frame: factor 1 - sum_j P_ij(dt).
    M-step     exact end-point-conditioned expected jump counts and occupancy times
               (Van Loan block exponentials), emission parameters by numerical maximisation of the
               expected complete-data log-likelihood from sufficient statistics.

Standard HMM (baseline)
    stationary discrete-time chain, free N x N transition matrix, free per-state variance,
    emission on the destination state only, Delta t ignored. States are ordered by variance.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize

END_TOL = 3
MAX_DF = 8          # frame gaps above this are clipped for table lookup (max observed gap is 6)
LOG2PI = np.log(2 * np.pi)


# ------------------------------------------------------------------------------------------ data
class MovieData:
    """Per-movie arrays (sorted by track, frame) plus track-level metadata."""

    def __init__(self, df: pd.DataFrame, dt: float, n_frames: int, n_bins: int):
        df = df.sort_values(["track_id", "frame"], kind="mergesort").reset_index(drop=True)
        self.df = df
        self.dt, self.n_frames, self.n_bins = float(dt), int(n_frames), int(n_bins)
        tid = df["track_id"].to_numpy()
        brk = np.flatnonzero(tid[1:] != tid[:-1]) + 1
        self.starts = np.r_[0, brk]
        self.lengths = np.diff(np.r_[self.starts, len(df)])
        self.track_ids = tid[self.starts]
        x = df["x_um"].to_numpy(np.float64); y = df["y_um"].to_numpy(np.float64)
        f = df["frame"].to_numpy()
        self.frame = f
        dr2 = np.zeros(len(df)); dfr = np.ones(len(df), int)
        dr2[1:] = (x[1:] - x[:-1]) ** 2 + (y[1:] - y[:-1]) ** 2
        dfr[1:] = f[1:] - f[:-1]
        dr2[self.starts] = 0.0; dfr[self.starts] = 1
        self.dr2 = dr2
        self.dfi = np.clip(dfr, 1, MAX_DF) - 1                      # gap-table index
        tmid = (f - 0.5 * dfr) * self.dt                              # step midpoint time
        self.bin = np.clip((tmid / (self.n_frames * self.dt) * n_bins).astype(int), 0, n_bins - 1)
        last = f[self.starts + self.lengths - 1]
        self.censored = last >= self.n_frames - 1 - END_TOL
        self.frame0 = f[self.starts] == 0
        self.first_bin = np.clip((f[self.starts] * self.dt / (self.n_frames * self.dt) * n_bins).astype(int), 0, n_bins - 1)
        self.last_bin = np.clip((last * self.dt / (self.n_frames * self.dt) * n_bins).astype(int), 0, n_bins - 1)

    def subset(self, track_index):
        """MovieData restricted to the given track indices (same movie geometry)."""
        rows = np.concatenate([np.arange(self.starts[i], self.starts[i] + self.lengths[i]) for i in np.sort(track_index)])
        return MovieData(self.df.iloc[rows], self.dt, self.n_frames, self.n_bins)

    def batches(self, budget_cells: int):
        order = np.argsort(self.lengths, kind="stable")
        cur, cur_max = [], 0
        for i in order:
            L = self.lengths[i]
            if cur and max(cur_max, L) * (len(cur) + 1) > budget_cells:
                yield np.array(cur)
                cur, cur_max = [], 0
            cur.append(i); cur_max = max(cur_max, L)
        if cur:
            yield np.array(cur)

    def pad(self, idx):
        L = self.lengths[idx]
        T = int(L.max())
        B = len(idx)
        rows = self.starts[idx][:, None] + np.arange(T)[None, :]
        valid = np.arange(T)[None, :] < L[:, None]
        rows = np.where(valid, rows, self.starts[idx][:, None])
        return dict(rows=rows, valid=valid, L=L, B=B, T=T,
                    dr2=np.where(valid, self.dr2[rows], 0.0),
                    dfi=np.where(valid, self.dfi[rows], 0),
                    bin=np.where(valid, self.bin[rows], 0))


# ------------------------------------------------------------------------------------------ params
@dataclass
class CTParams:
    N: int
    dt: float
    A: float = 0.5
    delta: float = 0.24
    sig2: float = 1e-3
    u: np.ndarray = field(default_factory=lambda: np.array([0.01]))   # kon * c per time bin
    kloss: float = 0.01
    prior_floor: float = 1e-3
    s_grid: np.ndarray | None = None     # per-track mobility multipliers (None = homogeneous D)
    s_prior: np.ndarray | None = None    # mixing weights over s_grid (learned, NPMLE)
    beta: float = 1.0                    # gain law  u (N-k)^beta      (Stage 5 generalisation)
    gamma: float = 1.0                   # loss law  kloss k^gamma
    fit_exponents: bool = False          # estimate beta, gamma by EM (otherwise held fixed)

    @property
    def D_anchor(self):
        """Movie-level anchor mobility = A * E[s] (particles scatter around the movie value)."""
        if self.s_grid is None:
            return self.A
        return float(self.A * np.sum(self.s_prior * self.s_grid))

    @property
    def D(self):
        k = np.arange(1, self.N + 1)
        return self.A / (k + self.delta)

    @property
    def kon(self):
        return float(self.u[0])


def generator(N, u, kloss, beta=1.0, gamma=1.0):
    k = np.arange(1, N + 1).astype(float)
    Q = np.zeros((N, N))
    up = u * (N - k) ** beta; dn = kloss * k ** gamma
    Q[np.arange(N - 1), np.arange(1, N)] = up[:-1]
    Q[np.arange(1, N), np.arange(N - 1)] = dn[1:]
    Q[np.arange(N), np.arange(N)] = -(up + dn)                  # includes leak 1 -> 0 (rate kloss)
    return Q


def van_loan(Q, E, t):
    """Integral_0^t expm(Q s) E expm(Q (t-s)) ds via a block matrix exponential."""
    n = Q.shape[0]
    M = np.zeros((2 * n, 2 * n))
    M[:n, :n] = Q; M[:n, n:] = E; M[n:, n:] = Q
    return expm(M * t)[:n, n:]


class CTTables:
    """Pre-computed transition matrices, priors and end factors for one parameter set."""

    def __init__(self, p: CTParams, n_bins: int):
        N, dt = p.N, p.dt
        u = np.broadcast_to(np.asarray(p.u, float), (n_bins,))
        self.Q = np.array([generator(N, u[b], p.kloss, p.beta, p.gamma) for b in range(n_bins)])
        self.P = np.empty((MAX_DF, n_bins, N, N))
        for b in range(n_bins):
            P1 = expm(self.Q[b] * dt)
            Pk = np.eye(N)
            for d in range(MAX_DF):
                Pk = Pk @ P1
                self.P[d, b] = Pk
        self.P = np.maximum(self.P, 1e-300)
        self.end = np.clip(1 - self.P[0].sum(-1), 1e-300, 1)        # (n_bins, N) detach before next frame
        us = (np.arange(8) + 0.5) / 8
        e1 = np.zeros(N); e1[0] = 1
        pri = np.array([np.mean([e1 @ expm(self.Q[b] * s * dt) for s in us], axis=0) for b in range(n_bins)])
        pri = pri / pri.sum(1, keepdims=True)
        self.prior = (1 - p.prior_floor) * pri + p.prior_floor / N
        D = p.D
        Dij = D[:, None] + D[None, :]
        gaps = (np.arange(MAX_DF) + 1) * dt
        self.Dg = Dij[None] * gaps[:, None, None]
        self.sig2 = p.sig2
        self.V = self.Dg + 2 * p.sig2                                # (MAX_DF, N, N) per-axis variance
        self.logV = np.log(self.V)

    def scaled(self, sc):
        """Shallow copy with mobility multiplied by sc (transitions unchanged)."""
        import copy
        t = copy.copy(self)
        t.V = sc * self.Dg + 2 * self.sig2
        t.logV = np.log(t.V)
        return t


class StdTables:
    """Standard discrete-time HMM tables, mimicking the CTTables interface."""

    def __init__(self, Pm, var, pi, n_bins):
        N = len(var)
        self.P = np.broadcast_to(np.maximum(Pm, 1e-300), (MAX_DF, n_bins, N, N))
        self.end = np.ones((n_bins, N))
        self.prior = np.broadcast_to(pi, (n_bins, N))
        self.V = np.broadcast_to(np.broadcast_to(var[None, :], (N, N)), (MAX_DF, N, N))
        self.logV = np.log(self.V)


# ------------------------------------------------------------------------------------------ engine
def _psi(tab, dr2, dfi, bn, valid):
    """Pair potentials Psi[b,i,j] = P_ij * exp(logE_ij - m) for one time step; returns (Psi, m)."""
    V = tab.V[dfi]; lV = tab.logV[dfi]
    logE = -LOG2PI - lV - dr2[:, None, None] / (2 * V)
    m = logE.max(axis=(1, 2))
    Psi = tab.P[dfi, bn] * np.exp(logE - m[:, None, None])
    if not valid.all():
        N = Psi.shape[1]
        Psi[~valid] = np.eye(N)
        m = np.where(valid, m, 0.0)
    return Psi, m


def forward_backward(md: MovieData, idx, tab, censored, want_stats=True, weights=None, want_gamma=True, node=None):
    """Run scaled forward-backward on a batch of tracks.

    Returns dict with loglik per track, gamma (B,T,N) and (optionally) sufficient statistics:
      W[g]    sum xi / P   per (gap, bin) group   (for Van Loan CT statistics)
      Xi[g]   sum xi       per group              (standard-HMM transitions)
      Sn[d], Sr[d]  sum xi and sum xi*dr2 per gap (emission statistics, pair-indexed)
      g0      sum gamma at the first observation
    node: optional (n_rows, N) extra log node potentials (e.g. a neural scaled likelihood, Stage 9),
          multiplied into every time step including the first observation.
    """
    a = md.pad(idx)
    en = None
    if node is not None:
        en = np.exp(node - node.max(1, keepdims=True))[a["rows"]]
        en[~a["valid"]] = 1.0
    B, T, valid = a["B"], a["T"], a["valid"]
    N = tab.P.shape[-1]
    nb = tab.P.shape[1]
    first_bin = md.first_bin[idx]
    pri = tab.prior[first_bin].copy()
    pri[md.frame0[idx]] = 1.0 / N
    end = np.where(censored[idx][:, None], 1.0, tab.end[md.last_bin[idx]])

    alpha = np.empty((B, T, N))
    logc = np.zeros(B)
    if en is not None:
        pri = pri * en[:, 0]
    alpha[:, 0] = pri
    for t in range(1, T):
        Psi, m = _psi(tab, a["dr2"][:, t], a["dfi"][:, t], a["bin"][:, t], valid[:, t])
        if en is not None:
            Psi = Psi * en[:, t, None, :]
        v = np.einsum("bi,bij->bj", alpha[:, t - 1], Psi)
        c = v.sum(1)
        alpha[:, t] = v / c[:, None]
        logc += np.log(c) + m
    z = (alpha[:, -1] * end).sum(1)
    ll = logc + np.log(z)

    gamma = np.empty((B, T, N)) if want_gamma else np.empty((B, 1, N))
    beta = end / z[:, None]
    if want_gamma or T == 1:
        gamma[:, -1] = alpha[:, -1] * beta
    out = dict(ll=ll, idx=idx, rows=a["rows"], valid=valid)
    if want_stats:
        G = MAX_DF * nb
        W = np.zeros(G * N * N); Xi = np.zeros(G * N * N)
        Sn = np.zeros(MAX_DF * N * N); Sr = np.zeros(MAX_DF * N * N)
        off = np.arange(N * N)
    for t in range(T - 1, 0, -1):
        Psi, m = _psi(tab, a["dr2"][:, t], a["dfi"][:, t], a["bin"][:, t], valid[:, t])
        if en is not None:
            Psi = Psi * en[:, t, None, :]
        v = np.einsum("bi,bij->bj", alpha[:, t - 1], Psi)
        c = v.sum(1)
        if want_stats:
            xi = alpha[:, t - 1, :, None] * Psi * beta[:, None, :] / c[:, None, None]
            s = xi.sum((1, 2), keepdims=True)
            xi = np.where(s > 0, xi / np.where(s > 0, s, 1), 0)
            if weights is not None:
                xi = xi * weights[:, None, None]
            vt = valid[:, t]
            xi = xi[vt]
            if xi.size:
                g = a["dfi"][vt, t] * nb + a["bin"][vt, t]
                gi = (g[:, None] * N * N + off).ravel()
                Pg = tab.P[a["dfi"][vt, t], a["bin"][vt, t]]
                W += np.bincount(gi, (xi / Pg).ravel(), G * N * N)
                Xi += np.bincount(gi, xi.ravel(), G * N * N)
                di = (a["dfi"][vt, t][:, None] * N * N + off).ravel()
                Sn += np.bincount(di, xi.ravel(), MAX_DF * N * N)
                Sr += np.bincount(di, (xi * a["dr2"][vt, t][:, None, None]).ravel(), MAX_DF * N * N)
        beta = np.einsum("bij,bj->bi", Psi, beta) / c[:, None]
        if want_gamma or t == 1:
            gamma[:, t - 1 if want_gamma else 0] = alpha[:, t - 1] * beta
    gamma /= gamma.sum(-1, keepdims=True)
    out["gamma"] = gamma
    if want_stats:
        out.update(W=W.reshape(MAX_DF, nb, N, N), Xi=Xi.reshape(MAX_DF, nb, N, N),
                   Sn=Sn.reshape(MAX_DF, N, N), Sr=Sr.reshape(MAX_DF, N, N),
                   g0=(gamma[:, 0] * (1.0 if weights is None else weights[:, None])).sum(0))
    return out


def viterbi(md: MovieData, idx, tab, censored):
    a = md.pad(idx)
    B, T, valid = a["B"], a["T"], a["valid"]
    N = tab.P.shape[-1]
    pri = tab.prior[md.first_bin[idx]].copy()
    pri[md.frame0[idx]] = 1.0 / N
    end = np.where(censored[idx][:, None], 1.0, tab.end[md.last_bin[idx]])
    delta = np.log(pri)
    back = np.zeros((B, T, N), np.int8 if N < 128 else np.int16)
    for t in range(1, T):
        Psi, _ = _psi(tab, a["dr2"][:, t], a["dfi"][:, t], a["bin"][:, t], valid[:, t])
        s = delta[:, :, None] + np.log(np.maximum(Psi, 1e-300))
        back[:, t] = s.argmax(1)
        delta = s.max(1)
    delta = delta + np.log(end)
    path = np.zeros((B, T), int)
    path[:, -1] = delta.argmax(1)
    for t in range(T - 1, 0, -1):
        path[:, t - 1] = back[np.arange(B), t, path[:, t]]
    return path


# ------------------------------------------------------------------------------------------ E-step
def e_step(md, tab, budget=300_000, want_gamma=False):
    N = tab.P.shape[-1]
    nb = tab.P.shape[1]
    tot = dict(ll=0.0, W=np.zeros((MAX_DF, nb, N, N)), Xi=np.zeros((MAX_DF, nb, N, N)),
               Sn=np.zeros((MAX_DF, N, N)), Sr=np.zeros((MAX_DF, N, N)), g0=np.zeros(N))
    gam = np.zeros((len(md.df), N)) if want_gamma else None
    ll_track = np.zeros(len(md.lengths))
    for idx in md.batches(budget // max(N // 6, 1)):
        r = forward_backward(md, idx, tab, md.censored, want_gamma=want_gamma)
        ll_track[idx] = r["ll"]
        tot["ll"] += r["ll"].sum()
        for k_ in ("W", "Xi", "Sn", "Sr", "g0"):
            tot[k_] += r[k_]
        if want_gamma:
            gam[r["rows"][r["valid"]]] = r["gamma"][r["valid"]]
    tot["ll_track"] = ll_track
    tot["gamma"] = gam
    return tot


def forward_ll(md: MovieData, idx, tab, censored):
    """Forward pass only: log-likelihood per track."""
    a = md.pad(idx)
    B, T, valid = a["B"], a["T"], a["valid"]
    N = tab.P.shape[-1]
    al = tab.prior[md.first_bin[idx]].copy()
    al[md.frame0[idx]] = 1.0 / N
    end = np.where(censored[idx][:, None], 1.0, tab.end[md.last_bin[idx]])
    logc = np.zeros(B)
    for t in range(1, T):
        Psi, m = _psi(tab, a["dr2"][:, t], a["dfi"][:, t], a["bin"][:, t], valid[:, t])
        v = np.einsum("bi,bij->bj", al, Psi)
        c = v.sum(1)
        al = v / c[:, None]
        logc += np.log(c) + m
    return logc + np.log((al * end).sum(1))


def fb_stacked(md, idx, tab, grid, lpri, want_gamma=False):
    """Forward-backward with the mobility multipliers stacked into the batch dimension.

    Row r = b * ns + j holds track idx[b] evaluated with multiplier grid[j]. One forward pass gives
    the per-(track, s) likelihoods -> posterior weights over s; one backward pass accumulates the
    weighted sufficient statistics. Identical arithmetic to running ns separate passes, but with a
    single Python loop over time (the dominant cost for small batches).
    """
    a = md.pad(idx)
    B, T = a["B"], a["T"]
    N = tab.P.shape[-1]; nb = tab.P.shape[1]
    ns = len(grid); R = B * ns
    rep = np.repeat(np.arange(B), ns); sr = np.tile(np.arange(ns), B)
    dr2, dfi, bn, valid = a["dr2"][rep], a["dfi"][rep], a["bin"][rep], a["valid"][rep]
    Vall = grid[:, None, None, None] * tab.Dg[None] + 2 * tab.sig2
    lVall = np.log(Vall)
    pri = tab.prior[md.first_bin[idx]].copy()
    pri[md.frame0[idx]] = 1.0 / N
    end = np.where(md.censored[idx][:, None], 1.0, tab.end[md.last_bin[idx]])
    pri, end = pri[rep], end[rep]
    eye = np.eye(N)

    def psi(t):
        d = dfi[:, t]
        V = Vall[sr, d]
        logE = -LOG2PI - lVall[sr, d] - dr2[:, t, None, None] / (2 * V)
        m = logE.max(axis=(1, 2))
        Ps = tab.P[d, bn[:, t]] * np.exp(logE - m[:, None, None])
        v = valid[:, t]
        if not v.all():
            Ps[~v] = eye
            m = np.where(v, m, 0.0)
        return Ps, m

    alpha = np.empty((R, T, N))
    alpha[:, 0] = pri
    logc = np.zeros(R)
    for t in range(1, T):
        Ps, m = psi(t)
        v = np.matmul(alpha[:, t - 1, None, :], Ps)[:, 0]
        c = v.sum(1)
        alpha[:, t] = v / c[:, None]
        logc += np.log(c) + m
    z = (alpha[:, -1] * end).sum(1)
    L = (logc + np.log(z)).reshape(B, ns) + lpri
    mx = L.max(1, keepdims=True)
    w = np.exp(L - mx); zz = w.sum(1, keepdims=True); w /= zz
    ll = (mx + np.log(zz))[:, 0]
    wr = w.ravel()

    G = MAX_DF * nb
    W = np.zeros(G * N * N); Xi = np.zeros(G * N * N)
    Sn = np.zeros(ns * MAX_DF * N * N); Sr = np.zeros(ns * MAX_DF * N * N)
    off = np.arange(N * N)
    beta = end / z[:, None]
    gamma = np.empty((R, T, N)) if want_gamma else None
    if want_gamma:
        gamma[:, -1] = alpha[:, -1] * beta
    for t in range(T - 1, 0, -1):
        Ps, m = psi(t)
        v = np.matmul(alpha[:, t - 1, None, :], Ps)[:, 0]
        c = v.sum(1)
        xi = alpha[:, t - 1, :, None] * Ps * beta[:, None, :] / c[:, None, None]
        ssum = xi.sum((1, 2))
        vt = valid[:, t] & (ssum > 0) & (wr > 1e-6)
        if vt.any():
            x = xi[vt] * (wr[vt] / ssum[vt])[:, None, None]
            d = dfi[vt, t]; bb = bn[vt, t]
            gi = ((d * nb + bb)[:, None] * N * N + off).ravel()
            W += np.bincount(gi, (x / tab.P[d, bb]).ravel(), G * N * N)
            Xi += np.bincount(gi, x.ravel(), G * N * N)
            di = (((sr[vt] * MAX_DF) + d)[:, None] * N * N + off).ravel()
            Sn += np.bincount(di, x.ravel(), ns * MAX_DF * N * N)
            Sr += np.bincount(di, (x * dr2[vt, t][:, None, None]).ravel(), ns * MAX_DF * N * N)
        beta = np.matmul(Ps, beta[:, :, None])[:, :, 0] / c[:, None]
        if want_gamma:
            gamma[:, t - 1] = alpha[:, t - 1] * beta
    g0r = alpha[:, 0] * beta
    g0r /= g0r.sum(1, keepdims=True)
    out = dict(ll=ll, w=w, rows=a["rows"], valid=a["valid"],
               W=W.reshape(MAX_DF, nb, N, N), Xi=Xi.reshape(MAX_DF, nb, N, N),
               Sn=Sn.reshape(ns, MAX_DF, N, N), Sr=Sr.reshape(ns, MAX_DF, N, N),
               g0=(g0r * wr[:, None]).sum(0))
    if want_gamma:
        gamma /= gamma.sum(-1, keepdims=True)
        out["gamma"] = (gamma.reshape(B, ns, T, N) * w[:, :, None, None]).sum(1)
    return out


def e_step_het(md, tab, p, budget=300_000, want_gamma=False):
    """E-step marginalising a per-track mobility multiplier s ~ p.s_prior on p.s_grid
    (transition statistics summed over s; emission statistics kept per s)."""
    N = tab.P.shape[-1]; nb = tab.P.shape[1]
    grid, lpri = np.asarray(p.s_grid, float), np.log(np.asarray(p.s_prior))
    ns = len(grid)
    tot = dict(ll=0.0, W=np.zeros((MAX_DF, nb, N, N)), Xi=np.zeros((MAX_DF, nb, N, N)),
               Sn=np.zeros((ns, MAX_DF, N, N)), Sr=np.zeros((ns, MAX_DF, N, N)), g0=np.zeros(N),
               s_post_sum=np.zeros(ns))
    gam = np.zeros((len(md.df), N)) if want_gamma else None
    ll_track = np.zeros(len(md.lengths))
    s_post = np.zeros((len(md.lengths), ns))
    for idx in md.batches(max(budget // (ns * max(N // 6, 1)), 4000)):
        r = fb_stacked(md, idx, tab, grid, lpri, want_gamma)
        ll_track[idx] = r["ll"]; s_post[idx] = r["w"]; tot["s_post_sum"] += r["w"].sum(0)
        for k_ in ("W", "Xi", "Sn", "Sr", "g0"):
            tot[k_] += r[k_]
        if want_gamma:
            v = r["valid"]
            gam[r["rows"][v]] = r["gamma"][v]
    tot["ll"] = float(ll_track.sum()); tot["ll_track"] = ll_track; tot["s_post"] = s_post
    tot["gamma"] = gam
    return tot


# ------------------------------------------------------------------------------------------ CT M-step
def ct_expected_counts(p: CTParams, W, n_bins, per_state=False):
    """Expected up/down jumps and exposures from W[g] = sum_t xi_t / P_t (end-point conditioning)."""
    N, dt = p.N, p.dt
    k = np.arange(1, N + 1)
    u = np.broadcast_to(np.asarray(p.u, float), (n_bins,))
    up = np.zeros(n_bins); dn = 0.0; free_exp = np.zeros(n_bins); bond_exp = 0.0
    if per_state:
        ps = dict(up=np.zeros(N), dn=np.zeros(N), T=np.zeros(N), up_b=np.zeros((n_bins, N)), T_b=np.zeros((n_bins, N)))
    for b in range(n_bins):
        Q = generator(N, u[b], p.kloss, p.beta, p.gamma)
        Eup = np.diag(np.diag(Q, 1), 1)
        Edn = np.diag(np.diag(Q, -1), -1)
        for d in range(MAX_DF):
            Wg = W[d, b]
            if Wg.sum() <= 0:
                continue
            t = (d + 1) * dt
            up[b] += np.sum(Wg * van_loan(Q, Eup, t))
            dn += np.sum(Wg * van_loan(Q, Edn, t))
            free_exp[b] += np.sum(Wg * van_loan(Q, np.diag(N - k).astype(float), t))
            bond_exp += np.sum(Wg * van_loan(Q, np.diag(k).astype(float), t))
            if per_state:
                for a_ in range(N):
                    Ea = np.zeros((N, N)); Ea[a_, a_] = 1
                    Ta = np.sum(Wg * van_loan(Q, Ea, t))
                    ps["T"][a_] += Ta; ps["T_b"][b, a_] += Ta
                    if a_ < N - 1:
                        Eu = np.zeros((N, N)); Eu[a_, a_ + 1] = Q[a_, a_ + 1]
                        x = np.sum(Wg * van_loan(Q, Eu, t)); ps["up"][a_] += x; ps["up_b"][b, a_] += x
                    if a_ > 0:
                        Ed = np.zeros((N, N)); Ed[a_, a_ - 1] = Q[a_, a_ - 1]
                        ps["dn"][a_] += np.sum(Wg * van_loan(Q, Ed, t))
    out = dict(up=up, dn=dn, free_exp=free_exp, bond_exp=bond_exp)
    if per_state:
        out["per_state"] = ps
    return out


def m_step_emission(p: CTParams, Sn, Sr, fix_delta=False, fix_sig2=None):
    N, dt = p.N, p.dt
    k = np.arange(1, N + 1)
    gaps = (np.arange(MAX_DF) + 1) * dt

    def nll(th):
        A = np.exp(th[0]); d = p.delta if fix_delta else th[1]
        s2 = fix_sig2 if fix_sig2 is not None else np.exp(th[-1])
        D = A / (k + d)
        Dg = (D[:, None] + D[None, :])[None] * gaps[:, None, None]
        if Sn.ndim == 4:                                  # per-track mobility multipliers
            V = p.s_grid[:, None, None, None] * Dg[None] + 2 * s2
        else:
            V = Dg + 2 * s2
        return float(np.sum(Sn * np.log(V) + Sr / (2 * V)))

    th0 = [np.log(p.A)] + ([] if fix_delta else [p.delta]) + ([] if fix_sig2 is not None else [np.log(max(p.sig2, 1e-6))])
    bnds = [(np.log(1e-3), np.log(20))] + ([] if fix_delta else [(-0.6, 3.0)]) + ([] if fix_sig2 is not None else [(np.log(1e-7), np.log(0.2))])
    r = minimize(nll, th0, bounds=bnds, method="L-BFGS-B")
    A = float(np.exp(r.x[0])); d = p.delta if fix_delta else float(r.x[1])
    s2 = fix_sig2 if fix_sig2 is not None else float(np.exp(r.x[-1]))
    return A, d, s2


def _em_map(md, p, fix_delta, fix_sig2, const_c, budget, n_detach):
    """One EM step. Returns (new params, log-likelihood of the *input* params)."""
    tab = CTTables(p, md.n_bins)
    st = e_step(md, tab, budget) if p.s_grid is None else e_step_het(md, tab, p, budget)
    ec = ct_expected_counts(p, st["W"], md.n_bins, per_state=p.fit_exponents)
    if p.fit_exponents:                    # exact M-step for (u_b, beta) and (kloss, gamma)
        from phagekin.hazards import _prof_gain, _prof_loss
        from scipy.optimize import minimize_scalar
        ps = ec["per_state"]; N = p.N; k = np.arange(1, N + 1).astype(float)
        U, Tg, x = ps["up_b"][:, :N - 1], ps["T_b"][:, :N - 1], N - k[:N - 1]
        if const_c:
            U, Tg = U.sum(0, keepdims=True), Tg.sum(0, keepdims=True)
        b = minimize_scalar(lambda v: _prof_gain(v, U, Tg, x)[0], bounds=(0.05, 3), method="bounded").x
        u = np.broadcast_to(_prof_gain(b, U, Tg, x)[1], (md.n_bins,)).copy()
        L = ps["dn"].copy(); L[0] = n_detach
        g = minimize_scalar(lambda v: _prof_loss(v, L, ps["T"], k)[0], bounds=(0.05, 3), method="bounded").x
        kloss = _prof_loss(g, L, ps["T"], k)[1]
        A, d, s2 = m_step_emission(p, st["Sn"], st["Sr"], fix_delta, fix_sig2)
        pri = st["s_post_sum"] + 0.5 if p.s_grid is not None else None
        extra = dict(s_prior=pri / pri.sum()) if pri is not None else {}
        return replace(p, u=np.maximum(u, 1e-7), kloss=max(kloss, 1e-7), A=A, delta=d, sig2=s2, beta=float(b),
                       gamma=float(g), **extra), st["ll"]
    if const_c:
        u = np.full(md.n_bins, ec["up"].sum() / max(ec["free_exp"].sum(), 1e-12))
    else:
        ok = ec["free_exp"] > 1e-9
        u = np.where(ok, ec["up"] / np.where(ok, ec["free_exp"], 1), np.nan)
        u = np.where(np.isfinite(u), u, np.nanmean(u))
    kloss = (ec["dn"] + n_detach) / max(ec["bond_exp"], 1e-12)
    A, d, s2 = m_step_emission(p, st["Sn"], st["Sr"], fix_delta, fix_sig2)
    extra = {}
    if p.s_grid is not None:
        pri = st["s_post_sum"] + 0.5
        extra["s_prior"] = pri / pri.sum()
    return replace(p, u=np.maximum(u, 1e-7), kloss=max(kloss, 1e-7), A=A, delta=d, sig2=s2, **extra), st["ll"]


def _to_vec(p):
    return np.r_[np.log(p.u), np.log(p.kloss), np.log(p.A), p.delta, np.log(p.sig2), p.beta, p.gamma]


def _from_vec(p, v, nb):
    return replace(p, u=np.exp(v[:nb]), kloss=float(np.exp(v[nb])), A=float(np.exp(v[nb + 1])),
                   delta=float(np.clip(v[nb + 2], -0.6, 3.0)), sig2=float(np.exp(np.clip(v[nb + 3], np.log(1e-7), np.log(0.2)))),
                   beta=float(np.clip(v[nb + 4], 0.05, 3)), gamma=float(np.clip(v[nb + 5], 0.05, 3)))


def fit_ct(md: MovieData, p0: CTParams, n_iter=40, tol=1e-7, fix_delta=False, fix_sig2=None,
           const_c=False, verbose=False, budget=300_000, squarem=True):
    """EM for the physical CT-HMM, accelerated with SQUAREM (Varadhan & Roland 2008) on
    log-transformed parameters with a monotone fallback. n_iter counts E-steps.
    Returns (params, history list of (E-step index, loglik, params))."""
    nb = md.n_bins
    p = replace(p0, u=np.broadcast_to(np.asarray(p0.u, float), (nb,)).copy())
    n_detach = float((~md.censored).sum())
    hist, n_e = [], 0
    args_ = (fix_delta, fix_sig2, const_c, budget, n_detach)

    def log(pp, ll):
        hist.append(dict(e=n_e, ll=ll, A=pp.A, D_anchor=pp.D_anchor, delta=pp.delta, sig2=pp.sig2, kon=pp.kon, kloss=pp.kloss, beta=pp.beta, gamma=pp.gamma))
        if verbose:
            print(f"    E{n_e:3d} ll={ll:.3f} A={pp.A:.4f} d={pp.delta:.3f} s={np.sqrt(pp.sig2):.4f} "
                  f"kon={pp.kon:.5f} kloss={pp.kloss:.5f}", flush=True)

    prev = -np.inf
    while n_e < n_iter:
        p1, ll0 = _em_map(md, p, *args_); n_e += 1
        log(p, ll0)
        if np.isfinite(prev) and abs(ll0 - prev) < tol * abs(ll0):
            break
        prev = ll0
        if not squarem:
            p = p1
            continue
        p2, ll1 = _em_map(md, p1, *args_); n_e += 1
        v0, v1, v2 = _to_vec(p), _to_vec(p1), _to_vec(p2)
        r, w = v1 - v0, v2 - 2 * v1 + v0
        if np.linalg.norm(w) < 1e-12:
            p = p2
            continue
        a = min(-np.linalg.norm(r) / np.linalg.norm(w), -1.0)
        pe = _from_vec(p, v0 - 2 * a * r + a * a * w, nb)
        p3, lle = _em_map(md, pe, *args_); n_e += 1
        if np.isfinite(lle) and lle >= ll1:
            p = p3                     # extrapolated point accepted (one EM step taken from it)
        else:
            p = p2                     # fall back to plain EM
    return p, hist


def decode_ct(md: MovieData, p: CTParams, budget=300_000):
    """Posterior marginals, posterior mean, MAP-marginal and Viterbi path for every row.
    With per-track mobility multipliers, Viterbi uses each track's MAP multiplier."""
    tab = CTTables(p, md.n_bins)
    N = p.N
    het = p.s_grid is not None
    st = e_step_het(md, tab, p, budget, want_gamma=True) if het else e_step(md, tab, budget, want_gamma=True)
    vit = np.zeros(len(md.df), int)
    s_map = st["s_post"].argmax(1) if het else None
    for idx in md.batches(budget // max(N // 6, 1)):
        a = md.pad(idx)
        if het:
            path = np.zeros((len(idx), a["T"]), int)
            for j in np.unique(s_map[idx]):
                sel = s_map[idx] == j
                pj = viterbi(md, idx[sel], tab.scaled(p.s_grid[j]), md.censored)
                path[sel, :pj.shape[1]] = pj
        else:
            path = viterbi(md, idx, tab, md.censored)
        vit[a["rows"][a["valid"]]] = path[a["valid"]] + 1
    g = st["gamma"]
    out = dict(gamma=g, k_mean=g @ np.arange(1, N + 1), k_map=g.argmax(1) + 1, k_vit=vit,
               ll=st["ll"], ll_track=st["ll_track"], stats=st, tab=tab)
    if het:
        out["s_post"] = st["s_post"]
    return out


# ------------------------------------------------------------------------------------------ standard HMM
def fit_std(md: MovieData, N: int, var0: np.ndarray, n_iter=40, tol=1e-7, budget=300_000):
    """Baum-Welch for a stationary discrete-time Gaussian HMM (destination-state emissions)."""
    Pm = np.full((N, N), 0.02 / (N - 1)); np.fill_diagonal(Pm, 0.98)
    var = np.array(var0, float)
    pi = np.full(N, 1.0 / N)
    prev = -np.inf
    for it in range(n_iter):
        tab = StdTables(Pm, var, pi, md.n_bins)
        st = e_step(md, tab, budget)
        if np.isfinite(prev) and abs(st["ll"] - prev) < tol * abs(st["ll"]):
            break
        prev = st["ll"]
        X = st["Xi"].sum((0, 1))
        Pm = X / X.sum(1, keepdims=True)
        Sn_j = st["Sn"].sum((0, 1)); Sr_j = st["Sr"].sum((0, 1))
        var = np.maximum(Sr_j / (2 * np.maximum(Sn_j, 1e-12)), 1e-6)
        pi = st["g0"] / st["g0"].sum()
    order = np.argsort(-var)                       # fastest state -> k = 1
    tab = StdTables(Pm[np.ix_(order, order)], var[order], pi[order], md.n_bins)
    st = e_step(md, tab, budget, want_gamma=True)
    vit = np.zeros(len(md.df), int)
    for idx in md.batches(budget):
        path = viterbi(md, idx, tab, np.ones_like(md.censored))
        a = md.pad(idx)
        vit[a["rows"][a["valid"]]] = path[a["valid"]] + 1
    g = st["gamma"]
    return dict(gamma=g, k_map=g.argmax(1) + 1, k_vit=vit, k_mean=g @ np.arange(1, N + 1), ll=st["ll"],
                P=Pm[np.ix_(order, order)], var=var[order])


def fit_ct_fast(md: MovieData, p0: CTParams, max_rows=150_000, n_iter_sub=40, n_iter_full=6, seed=0, **kw):
    """EM on a random track subsample of ~max_rows positions, then a short warm-started EM on all data."""
    if len(md.df) > 1.3 * max_rows:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(md.lengths))
        take = order[:np.searchsorted(np.cumsum(md.lengths[order]), max_rows) + 1]
        p_sub, h1 = fit_ct(md.subset(take), p0, n_iter=n_iter_sub, **kw)
        p, h2 = fit_ct(md, p_sub, n_iter=n_iter_full, **kw)
        return p, h1 + h2
    return fit_ct(md, p0, n_iter=n_iter_sub, **kw)
