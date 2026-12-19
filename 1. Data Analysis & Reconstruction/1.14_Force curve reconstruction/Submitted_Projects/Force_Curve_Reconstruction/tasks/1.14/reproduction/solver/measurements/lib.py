from measure import *
from scipy.interpolate import CubicSpline
from scipy.linalg import qr
def uniform(m): return np.unique(np.round(np.linspace(0, N - 1, m)).astype(int))
class Model:                                  # same maths as common/p13_t114_pod.py Model
    def __init__(s, Fx):
        s.mu = Fx.mean(0); Z = Fx - s.mu
        s.C = np.cov(Z.T); w, V = np.linalg.eigh(s.C); s.Phi = V[:, ::-1]; s.ev = w[::-1]
    def qr(s, m): return np.sort(qr(s.Phi[:, :m].T, pivoting=True, mode="r")[1][:m])
    def K(s, idx, sig2):
        K = np.linalg.solve(s.C[np.ix_(idx, idx)] + sig2 * np.eye(len(idx)), s.C[idx]).T; return K
    def rec(s, Y, idx, sig2, K=None):
        K = s.K(idx, sig2) if K is None else K
        R = s.mu + (Y - s.mu[idx]) @ K.T; R[:, idx] = Y; return R
    def wiener(s, F):
        s2 = np.median(s.ev[-50:]); g = np.clip(1 - s2 / s.ev, 0, None)
        return s.mu + ((F - s.mu) @ s.Phi * g) @ s.Phi.T
def add74(f, m):
    """m positions in total, one of them 74: f(m) if it has 74, else f(m-1) plus 74 (topped up from f(m) if f(m-1) already had it)."""
    if 74 in f(m): return f(m)
    i = np.union1d(f(m - 1), [74]).astype(int)
    if len(i) < m: i = np.sort(np.append(i, [k for k in f(m) if k not in i][0]))
    return i
def positions(mod, name, m):
    if name in ("linear", "cubic", "gauss-u"): return uniform(m)
    if name == "gauss-qr": return mod.qr(m)
    if name == "gauss-u+74": return add74(uniform, m)
    if name == "gauss-qr+74": return add74(mod.qr, m)
METHODS = ["linear", "cubic", "gauss-u", "gauss-u+74", "gauss-qr", "gauss-qr+74"]
SIGS = 10.0 ** np.arange(-5, 1.01, 0.5)
def rmse(R, F): return np.sqrt(((R - F) ** 2).mean(1)) / np.ptp(F, axis=1)
def interp(Y, idx, kind):
    if kind == "cubic": return CubicSpline(idx, Y, axis=1)(X)
    j = np.clip(np.searchsorted(idx, X, "right") - 1, 0, len(idx) - 2); w = (X - idx[j]) / (idx[j + 1] - idx[j])
    return Y[:, j] * (1 - w) + Y[:, j + 1] * w
ROWS = np.arange(K) // 100
def folds():
    for b in range(7):
        te = ROWS // 10 == b; tr = (ROWS < b * 10 - 2) | (ROWS >= b * 10 + 12)
        yield b, np.where(tr)[0], np.where(te)[0]
def pick_sig(Ftr, rtr, name, m):
    """inner split: last 10 training rows validate, 2 rows buffer"""
    u = np.unique(rtr); v = np.isin(rtr, u[-10:]); t = np.isin(rtr, u[:-12])
    mo = Model(Ftr[t]); i = positions(mo, name, m)
    return min(SIGS, key=lambda s: np.median(rmse(mo.rec(Ftr[v][:, i], i, s), Ftr[v])))
def otsu(x):
    h, e = np.histogram(x[np.isfinite(x)], 256); c = (e[1:] + e[:-1]) / 2
    w = np.cumsum(h); t = w[-1]; s = np.cumsum(h * c)
    with np.errstate(all="ignore"): v = (s[-1] * w / t - s) ** 2 / (w * (t - w))
    return c[np.nanargmax(v[:-1])]
