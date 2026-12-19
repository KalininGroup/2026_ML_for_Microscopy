"""Quantized-diffusion HMM: hidden bond number n = 1..N sets the diffusion coefficient of a phage
on an LPS bilayer.

Model (per movie)
  step between consecutive observed positions (lag tau frames), per axis Gaussian with
      var_n = 2 D_n tau dt + 2 sigma2,   D_n = D1 / (1 + alpha (n-1))   ("alpha" law)
      "inv" law: alpha = 1 (D_n = D1/n, free-draining); "free" law: one D per state.
  bond kinetics: n -> n+1 at kon c(t) (N-n), n -> n-1 at gamma n (gamma = koff + kdig),
      n = 1 -> 0 at gamma = detachment = track end.  c(t) = relative LPS concentration,
      piecewise constant in K time bins (c = 1 in the first bin).
  track end before the movie end: detached within one frame, or tracking lost (prob eps).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit
from scipy.linalg import expm
from scipy.optimize import minimize

BAND = 4  # max bond change per observed step considered in the kernels
PI_NEW = 0.97  # P(n=1) at landing; the rest starts at n=2 (from the bond examples: ~3 %)


# ----------------------------------------------------------------------------- data
class Movie:
    def __init__(self, df: pd.DataFrame, dt: float, n_frames: int, K: int = 6):
        df = df.sort_values(["track_id", "frame"]).reset_index(drop=True)
        self.df = df
        self.dt, self.n_frames, self.K = dt, n_frames, K
        x, y = df.x_um.to_numpy(float), df.y_um.to_numpy(float)
        fr = df.frame.to_numpy(np.int64)
        tid = df.track_id.to_numpy()
        new = np.r_[True, tid[1:] != tid[:-1]]
        self.tstart = np.flatnonzero(new)
        self.tend = np.r_[self.tstart[1:], len(df)]
        lag = np.zeros(len(df), np.int64)
        r2 = np.zeros(len(df))
        same = ~new[1:]
        lag[:-1][same] = (fr[1:] - fr[:-1])[same]
        r2[:-1][same] = ((x[1:] - x[:-1]) ** 2 + (y[1:] - y[:-1]) ** 2)[same]
        self.lag, self.r2, self.frame = lag, r2, fr
        self.taumax = int(max(lag.max(), 1))
        self.tbin = np.minimum(fr * K // n_frames, K - 1).astype(np.int64)
        self.censored = (fr[self.tend - 1] >= n_frames - 1).astype(np.int64)

    def subset(self, tracks):
        """Movie restricted to the given track indices (for bootstrap / subsampled fits)."""
        idx = np.concatenate([np.arange(self.tstart[t], self.tend[t]) for t in tracks])
        new = Movie.__new__(Movie)
        new.dt, new.n_frames, new.K, new.taumax = self.dt, self.n_frames, self.K, self.taumax
        new.df = None
        for k in ("lag", "r2", "frame", "tbin"):
            setattr(new, k, getattr(self, k)[idx])
        lens = self.tend[tracks] - self.tstart[tracks]
        new.tstart = np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64)
        new.tend = np.cumsum(lens).astype(np.int64)
        new.censored = self.censored[tracks]
        return new


# ----------------------------------------------------------------------------- numba kernels
# Emission of a step depends on the state pair (n at the start, k at the end): a bond change
# happens somewhere inside the interval, so the step variance is the mean (var_n + var_k)/2.

@njit(cache=True)
def _pair(r2, Vt, Pm, out):
    """out[n,k] = P[n,k] * N(step | V[n,k]) / exp(m) within the band |n-k| <= BAND
    (larger jumps have negligible probability); returns m."""
    N = Vt.shape[0]
    w = BAND
    m = -1e300
    for n in range(N):
        for k in range(N):
            out[n, k] = 0.0
    for n in range(N):
        for k in range(max(0, n - w), min(N, n + w + 1)):
            v = Vt[n, k]
            le = -np.log(2 * np.pi * v) - r2 / (2 * v)
            out[n, k] = le
            if le > m:
                m = le
    for n in range(N):
        for k in range(max(0, n - w), min(N, n + w + 1)):
            out[n, k] = Pm[n, k] * np.exp(out[n, k] - m)
    return m


@njit(cache=True)
def _endf(cens, eps, dv, n):
    return 1.0 if cens == 1 else eps + (1 - eps) * dv[n]


@njit(cache=True)
def forward(r2, lag, tb, tstart, tend, cens, V, P, dvec, eps, pi0):
    """Per-track log-likelihoods."""
    N = V.shape[1]
    W = np.empty((N, N))
    a = np.empty(N)
    b = np.empty(N)
    out = np.zeros(tstart.shape[0])
    for i in range(tstart.shape[0]):
        total = 0.0
        s, e = tstart[i], tend[i]
        for n in range(N):
            a[n] = pi0[n]
        for j in range(s, e - 1):
            m = _pair(r2[j], V[lag[j]], P[tb[j], lag[j]], W)
            c = 0.0
            for k in range(N):
                acc = 0.0
                for n in range(max(0, k - BAND), min(N, k + BAND + 1)):
                    acc += a[n] * W[n, k]
                b[k] = acc
                c += acc
            if not c > 0.0:  # all states underflowed (extreme step): reset, heavy penalty
                for k in range(N):
                    b[k] = 1.0
                c = N * 1e-300
            for k in range(N):
                a[k] = b[k] / c
            total += np.log(c) + m + np.log(1 - eps)
        f = 0.0
        for n in range(N):
            f += a[n] * _endf(cens[i], eps, dvec[tb[e - 1]], n)
        total += np.log(f)
        out[i] = total
    return out


@njit(cache=True)
def posterior(r2, lag, tb, tstart, tend, cens, V, P, dvec, eps, pi0):
    """Forward-backward; per-position state posteriors (L x N)."""
    L = r2.shape[0]
    N = V.shape[1]
    A = np.zeros((L, N))
    W = np.empty((N, N))
    post = np.zeros((L, N))
    bvec = np.empty(N)
    nb = np.empty(N)
    for i in range(tstart.shape[0]):
        s, e = tstart[i], tend[i]
        for n in range(N):
            A[s, n] = pi0[n]
        for j in range(s, e - 1):
            _pair(r2[j], V[lag[j]], P[tb[j], lag[j]], W)
            c = 0.0
            for k in range(N):
                acc = 0.0
                for n in range(max(0, k - BAND), min(N, k + BAND + 1)):
                    acc += A[j, n] * W[n, k]
                A[j + 1, k] = acc
                c += acc
            if not c > 0.0:
                for k in range(N):
                    A[j + 1, k] = 1.0
                c = float(N)
            for k in range(N):
                A[j + 1, k] /= c
        for n in range(N):
            bvec[n] = _endf(cens[i], eps, dvec[tb[e - 1]], n)
        for j in range(e - 1, s - 1, -1):
            if j < e - 1:
                _pair(r2[j], V[lag[j]], P[tb[j], lag[j]], W)
                c = 0.0
                for n in range(N):
                    acc = 0.0
                    for k in range(max(0, n - BAND), min(N, n + BAND + 1)):
                        acc += W[n, k] * bvec[k]
                    nb[n] = acc
                    c += acc
                if not c > 0.0:
                    for n in range(N):
                        nb[n] = 1.0
                    c = float(N)
                for n in range(N):
                    bvec[n] = nb[n] / c
            z = 0.0
            for n in range(N):
                post[j, n] = A[j, n] * bvec[n]
                z += post[j, n]
            if not z > 0.0:
                for n in range(N):
                    post[j, n] = 1.0
                z = float(N)
            for n in range(N):
                post[j, n] /= z
    return post


@njit(cache=True)
def viterbi(r2, lag, tb, tstart, tend, cens, V, P, dvec, eps, pi0):
    L = r2.shape[0]
    N = V.shape[1]
    path = np.zeros(L, np.int64)
    W = np.empty((N, N))
    for i in range(tstart.shape[0]):
        s, e = tstart[i], tend[i]
        T = e - s
        delta = np.empty((T, N))
        psi = np.zeros((T, N), np.int64)
        for n in range(N):
            delta[0, n] = np.log(pi0[n] + 1e-300)
        for j in range(s, e - 1):
            _pair(r2[j], V[lag[j]], P[tb[j], lag[j]], W)
            t = j - s
            for k in range(N):
                best = -1e300
                arg = 0
                for n in range(max(0, k - BAND), min(N, k + BAND + 1)):
                    v = delta[t, n] + np.log(W[n, k] + 1e-300)
                    if v > best:
                        best = v
                        arg = n
                delta[t + 1, k] = best
                psi[t + 1, k] = arg
        best = -1e300
        arg = 0
        for n in range(N):
            v = delta[T - 1, n] + np.log(_endf(cens[i], eps, dvec[tb[e - 1]], n) + 1e-300)
            if v > best:
                best = v
                arg = n
        path[e - 1] = arg
        for t in range(T - 1, 0, -1):
            arg = psi[t, arg]
            path[s + t - 1] = arg
    return path + 1


# ----------------------------------------------------------------------------- model
class Model:
    """law in {"alpha", "inv", "free"}; params dict holds D1, alpha (or Dn), sigma2, kon, gamma,
    eps, c (array of K)."""

    # per-track D scale (particle-to-particle mobility scatter): lognormal, 3-point Gauss-Hermite
    GH_X = np.array([-np.sqrt(3), 0.0, np.sqrt(3)])
    GH_W = np.array([1 / 6, 2 / 3, 1 / 6])

    def __init__(self, N: int, law: str = "alpha", K: int = 6, hetero: bool = False):
        self.N, self.law, self.K, self.hetero = N, law, K, hetero

    # parameter vector <-> dict
    def unpack(self, th):
        N, K = self.N, self.K
        p = {}
        i = 0
        if self.law == "free":
            p["Dn"] = np.exp(np.cumsum(np.r_[th[0], -np.exp(th[1:N])]))  # monotone decreasing
            i = N
            p["D1"] = p["Dn"][0]
        else:
            p["D1"] = np.exp(th[0])
            i = 1
            if self.law == "alpha":
                p["alpha"] = np.exp(th[1])
                i = 2
            else:
                p["alpha"] = 1.0
            p["Dn"] = p["D1"] / (1 + p["alpha"] * np.arange(N))
        p["sigma2"] = np.exp(th[i]); i += 1
        p["kon"] = np.exp(th[i]); i += 1
        p["gamma"] = np.exp(th[i]); i += 1
        p["eps"] = 1 / (1 + np.exp(-th[i])); i += 1
        p["c"] = np.exp(np.r_[0.0, th[i:i + K - 1]]); i += K - 1
        p["sh"] = float(np.exp(th[i])) if self.hetero else 0.0
        return p

    def theta0(self, mv: Movie):
        st = mv.r2[(mv.lag == 1)]
        D1 = np.quantile(st, 0.9) / 4 / mv.dt / 1.5
        th = []
        if self.law == "free":
            th += [np.log(D1)] + [np.log(0.3)] * (self.N - 1)
        else:
            th += [np.log(D1)]
            if self.law == "alpha":
                th += [np.log(0.75)]
        th += [np.log(1e-3), np.log(0.01), np.log(0.01), -5.0] + [0.0] * (self.K - 1)
        if self.hetero:
            th += [np.log(0.1)]
        return np.array(th, float)

    def n_params(self):
        return (self.N if self.law == "free" else (2 if self.law == "alpha" else 1)) + 4 + self.K - 1 + int(self.hetero)

    def matrices(self, p, mv: Movie, scale=1.0):
        N, dt = self.N, mv.dt
        taus = np.arange(mv.taumax + 1)
        var = 2 * scale * p["Dn"][None, :] * taus[:, None] * dt + 2 * p["sigma2"]
        var[0] = 1.0
        V = 0.5 * (var[:, :, None] + var[:, None, :])  # (tau, n, k)
        P = np.zeros((self.K, mv.taumax + 1, N, N))
        dvec = np.zeros((self.K, N))
        n = np.arange(1, N + 1)
        for k in range(self.K):
            Q = np.zeros((N, N))
            up = p["kon"] * p["c"][k] * (N - n)
            dn = p["gamma"] * n
            Q[np.arange(N - 1), np.arange(1, N)] = up[:-1]
            Q[np.arange(1, N), np.arange(N - 1)] = dn[1:]
            Q[np.diag_indices(N)] = -(up + dn)
            P1 = expm(Q * dt)
            Pt = np.eye(N)
            for t in range(1, mv.taumax + 1):
                Pt = Pt @ P1
                P[k, t] = Pt
            dvec[k] = 1 - P1.sum(1)
        pi0 = np.zeros(N)
        pi0[0] = PI_NEW
        pi0[1] = 1 - PI_NEW
        return V, P, np.clip(dvec, 0, 1), pi0

    def _args(self, p, mv, scale=1.0):
        V, P, dvec, pi0 = self.matrices(p, mv, scale)
        return (mv.r2, mv.lag, mv.tbin, mv.tstart, mv.tend, mv.censored, V, P, dvec, p["eps"], pi0)

    def scales(self, p):
        return np.exp(self.GH_X * p["sh"]) if self.hetero else np.array([1.0])

    def track_ll(self, p, mv):
        """(n_scales, n_tracks) log-likelihoods plus log weights."""
        L = np.array([forward(*self._args(p, mv, s)) for s in self.scales(p)])
        lw = np.log(self.GH_W) if self.hetero else np.zeros(1)
        return L, lw

    def loglik(self, th, mv):
        p = self.unpack(th)
        L, lw = self.track_ll(p, mv)
        m = L.max(0)
        return float(np.sum(m + np.log(np.exp(L - m + lw[:, None]).sum(0))))

    def fit(self, mv: Movie, th0=None, maxiter=300, max_steps=None, seed=0):
        """Maximum likelihood (L-BFGS-B). max_steps: fit on a random subset of whole tracks
        holding about that many steps (decoding still uses all tracks)."""
        th0 = self.theta0(mv) if th0 is None else th0
        if max_steps and (mv.lag > 0).sum() > max_steps:
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(mv.tstart))
            nst = (mv.tend - mv.tstart - 1)[order]
            keep = np.sort(order[: np.searchsorted(np.cumsum(nst), max_steps) + 1])
            mv = mv.subset(keep)
        f = lambda th: -self.loglik(th, mv)
        bounds = [(-12, 4)] * len(th0)
        r = minimize(f, th0, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=maxiter, eps=1e-5))
        self.th, self.ll = r.x, -r.fun
        self.p = self.unpack(r.x)
        return self.p

    def decode(self, mv: Movie):
        """Posterior state probabilities (mixed over the D scale) and Viterbi path (at the most
        likely scale of each track)."""
        p = self.p
        if not self.hetero:
            args = self._args(p, mv)
            return posterior(*args), viterbi(*args)
        L, lw = self.track_ll(p, mv)
        R = L + lw[:, None]
        R = np.exp(R - R.max(0))
        R /= R.sum(0)  # (scale, track) responsibilities
        lens = mv.tend - mv.tstart
        post = 0.0
        vit = np.zeros(len(mv.r2), np.int64)
        best = np.repeat(R.argmax(0), lens)
        for si, s in enumerate(self.scales(p)):
            args = self._args(p, mv, s)
            post = post + posterior(*args) * np.repeat(R[si], lens)[:, None]
            v = viterbi(*args)
            vit[best == si] = v[best == si]
        self.track_scale = (self.scales(p)[:, None] * R).sum(0)
        return post, vit


def load_tracks(path):
    return pd.read_parquet(path)
