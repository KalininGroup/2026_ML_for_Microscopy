"""Drift estimators. Inputs: sensor readings every second, calibration runs, re-visit readings. No true values.

Every sensors-only map is  drift(t) = features(t) . w  with w from a ridge fit on calibration runs (one free offset
per run). 'bank' features: sensor readings (2 s smoothing) plus first-order lags (10 s to 2 h) of the mean reading, which
stand for parts that follow the holder slowly and carry no sensor. They are driven by the MEASURED temperature, so
they do not care whether the heater is run at constant power or under temperature control.
'kalman' features: states of a Kalman filter on the NOMINAL twin with unknown (random-walk) heater power.
Fusion: w and a smooth misfit are Gaussian unknowns; re-visits update them (same answer as a Kalman filter or
smoother with those states)."""
import itertools
import numpy as np
from scipy.signal import lfilter
from scipy.linalg import expm, solve_discrete_are
from twin import TwinParams, EXTRA, HEATER

PAIRS = list(itertools.combinations([.5, 1, 2, 4, 8, 16], 2))
CFG = dict(smooth=2.0, bank=(10, 40, 150, 600, 2400, 7000), lam=1.0, w_sd=30.0, w_rel=0.05, mis_amp=0.003, mis_len=800.0,
           q_heat=0.3, sensors=(0, 1, 2, 3))


def lag(s, tau, start=None):
    a = np.exp(-1.0 / tau)
    s0 = s[:20].mean(0) if start is None else start      # programmes begin in equilibrium with the room
    return lfilter([1 - a], [1, -a], s - s0, axis=0) + s0


def f_instant(s, c):
    return lag(s, c["smooth"])

def f_pair(q):
    def f(s, c):
        z = np.zeros(s.shape[1])
        return np.hstack([lag(s, q[0], z), lag(s, q[1], z)])
    return f

def f_bank(s, c):
    s = s[:, list(c["sensors"])]
    m = s.mean(1, keepdims=True)
    return np.hstack([lag(s, c["smooth"])] + [lag(m, tau) for tau in c["bank"]])


_kal = {}
def f_kalman(s, c):
    key = c["q_heat"]
    if key not in _kal:
        p = TwinParams(); ix = [i for i in range(7) if i != EXTRA]
        A = p.matrix()[np.ix_(ix, ix)]; n = 7
        M = np.zeros((n, n)); M[:6, :6] = A; M[HEATER, 6] = 1 / p.C[HEATER]
        F = expm(M); H = np.hstack([p.sens_W[:, ix], np.zeros((4, 1))])
        Q = np.diag([1e-6] * 6 + [key ** 2]); R = np.eye(4) * .03 ** 2
        P = solve_discrete_are(F.T, H.T, Q, R)
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
        _kal[key] = (F, H, K)
    F, H, K = _kal[key]
    s = s - s[:20].mean(0)
    x = np.zeros(7); X = np.empty((len(s), 7)); A = F - K @ H @ F
    for k in range(len(s)):
        x = A @ x + K @ s[k]; X[k] = x
    return X[:, :6]

def nominal_map():
    return TwinParams().drift_map()[:, [0, 1, 2, 3, 4, 5]].T


class Linear:
    """Ridge map with the usual Gaussian meaning: prior sd c['w_sd'] nm/K for each weight (scaled by lam)."""
    def __init__(self, feat, runs, c, lam=None, sd=None):
        self.feat, self.c = feat, c
        X, Y, I = [], [], []
        for r in runs:
            x = feat(r["sensors"], c)[r["k"]]; X.append(x - x.mean(0)); Y.append(r["drift"] - r["drift"].mean(0))
        X, Y = np.vstack(X), np.vstack(Y)
        if lam is None:
            lam = c["lam"] / c["w_sd"] ** 2
        N = X.T @ X + lam * np.eye(X.shape[1])
        self.w = np.linalg.solve(N, X.T @ Y)
        self.mis = np.sqrt(np.mean((Y - X @ self.w) ** 2, 0))
        self.train_err = float(np.mean((Y - X @ self.w) ** 2))
        self.cov = np.linalg.inv(N)                       # times misfit variance, per axis
    def predict(self, s):
        return self.feat(s, self.c) @ self.w


def old_two_lag(runs, c):
    """The earlier recipe: choose the pair of short lags with the lowest training error, ridge 0.01."""
    return min((Linear(f_pair(q), runs, c, lam=.01) for q in PAIRS), key=lambda m: m.train_err)


def rel_change(model, w):
    """The instrument may have changed since calibration: each weight may be off by w_rel (5%) of its value."""
    return model.c["w_rel"] ** 2 * np.diag(w ** 2)


def fuse(model, s, tr, zr, tq, causal, t0=None):
    """Update the sensor map with re-visits zr at times tr (first one = scan start). Returns drift at tq
    relative to the scan start t0 (default: the first re-visit). causal: each value uses only earlier re-visits."""
    c = model.c
    t0 = tr[0] if t0 is None else t0
    Phi = model.feat(s, c)
    ph = lambda t: np.column_stack([np.interp(t, np.arange(len(s)), Phi[:, j]) for j in range(Phi.shape[1])])
    p0 = ph(np.array([t0])); Ar, Aq = ph(tr) - p0, ph(tq) - p0
    out = np.empty((len(tq), 3)); sd = np.array([.5, .5, .3])
    rbf = lambda u, v: np.exp(-.5 * (np.subtract.outer(u, v) / c["mis_len"]) ** 2)
    k0 = lambda u, v: rbf(u, v) - rbf(u, t0)[:, None] - rbf(t0, v)[None] + 1       # smooth misfit, zero at t0
    # (m readings used, query points served): live estimates are rebuilt at every re-visit
    M = len(tr)
    blocks = [(M, np.ones(len(tq), bool))] if not causal else [
        (m, (tq >= tr[m - 1]) & (tq < (tr[m] if m < M else np.inf))) for m in range(1, M + 1)]
    for a in range(3):
        w = model.w[:, a]
        S = model.cov * max(model.mis[a], sd[a]) ** 2 + rel_change(model, w)
        out[:, a] = Aq @ w
        for m, q in blocks:
            if not q.any():
                continue
            R, Q, t_, u_ = Ar[:m], Aq[q], tr[:m], tq[q]
            amp2 = (c["mis_amp"] * np.abs(R @ w).max() + 1.0) ** 2   # 1 nm + 0.3% of the movement seen so far
            # 1e7 = variance of the unknown common offset of the tracking readings
            Krr = R @ S @ R.T + amp2 * k0(t_, t_) + 1e7 + np.eye(m) * sd[a] ** 2
            Kqr = Q @ S @ R.T + amp2 * k0(u_, t_)          # drift relative to t0 does not contain that offset
            res = zr[:m, a] - zr[0, a] - (R - R[0]) @ w
            out[q, a] += Kqr @ np.linalg.solve(Krr, res)
    return out


def rate_before(tr, zr, tq):
    """Common practice: drift rate from two readings 60 s apart just before the scan, then assumed constant."""
    return (tq - tr[1])[:, None] * (zr[1] - zr[0]) / (tr[1] - tr[0])

def rate_ends(tr, zr, tq):
    return (tq - tr[1])[:, None] * (zr[-1] - zr[1]) / (tr[-1] - tr[1])

def interp_after(tr, zr, tq):
    from scipy.interpolate import CubicSpline
    return CubicSpline(tr[1:], zr[1:] - zr[1])(tq)

def interp_live(tr, zr, tq):
    """Last re-visit plus the rate between the last two (the first interval uses the pre-scan rate)."""
    i = np.clip(np.searchsorted(tr, tq, side="right") - 1, 1, len(tr) - 1)
    return zr[i] - zr[1] + (tq - tr[i])[:, None] * (zr[i] - zr[i - 1]) / (tr[i] - tr[i - 1])[:, None]
