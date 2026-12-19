"""Agent a finalists for 1.14. Self-contained (numpy, scipy). Frozen; see SHA256 in REPORT.md.
Primary (A1): 8-part mixture of Gaussians, class-aware positions.   positions / fit_predict
Second  (A2): one Gaussian = plain linear map, joint positions.      positions2 / fit_predict2
train: whole training curves (n, 150), in raster order. kept_values: (k, m) values of new curves at idx. No other input."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
N = 150; X = np.arange(N)
SIG = 10.0 ** np.arange(-6, -0.9, 0.5)          # noise variance grid, relative to mean sample variance
rng_ = lambda F: np.ptp(F, axis=1)

def joint_cov(T, weight=True):
    Z = np.c_[T, T.max(1), T.min(1)]; w = 1 / rng_(T) ** 2 if weight else np.full(len(T), 1 / np.mean(rng_(T) ** 2))
    mu = (w[:, None] * Z).sum(0) / w.sum(); D = (Z - mu) * np.sqrt(w)[:, None]
    return D.T @ D / len(T)                       # units: (fraction of range)^2
def design(T, m, lp=0.0, la=0.0, force=(), sig=1e-5, weight=True, passes=6):
    C0 = joint_cov(T, weight); W = np.r_[np.full(N, 1 / N), lp, la]; force = list(force)
    down = lambda C, j: C - np.outer(C[:, j], C[j]) / (C[j, j] + sig)
    def best(C, S):
        d = np.diag(C)[:N] + sig; s = (W[:, None] * C[:, :N] ** 2).sum(0) / d; s[S] = -1
        return int(s.argmax())
    C = C0.copy(); S = []
    for j in force: S.append(j); C = down(C, j)
    while len(S) < m: j = best(C, S); S.append(j); C = down(C, j)
    for _ in range(passes):
        old = sorted(S)
        for i in range(len(force), m):
            R = S[:i] + S[i + 1:]; C = C0.copy()
            for j in R: C = down(C, j)
            S[i] = best(C, R)
        if sorted(S) == old: break
    return np.sort(S)
def gmm_labels(T, K, seed=0, q=8, it=60):
    """Soft EM on the first q principal scores (full training curves); returns responsibilities."""
    D = T - T.mean(0); U, s, _ = np.linalg.svd(D, full_matrices=False); Z = U[:, :q] * np.sqrt(len(T)); r = np.random.default_rng(seed)
    c = Z[r.choice(len(Z), 1)]
    for _ in range(K - 1):
        d = ((Z[:, None] - c[None]) ** 2).sum(2).min(1); c = np.r_[c, Z[r.choice(len(Z), 1, p=d / d.sum())]]
    P = np.eye(K)[((Z[:, None] - c[None]) ** 2).sum(2).argmin(1)]
    for _ in range(it):
        L = np.empty((len(Z), K))
        for k in range(K):
            n = P[:, k].sum() + 1e-9; mu = P[:, k] @ Z / n; E = Z - mu
            C = ((P[:, k, None] * E).T @ E + 5 * 0.1 * np.eye(Z.shape[1])) / (n + 5); cf = np.linalg.cholesky(C)
            L[:, k] = np.log(n / len(Z)) - np.log(np.diag(cf)).sum() - .5 * (np.linalg.solve(cf, E.T) ** 2).sum(0)
        P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    return P
class Gauss:
    def __init__(s, T, K=1, weight=True, tau=30, seed=0):
        w = 1 / rng_(T) ** 2 if weight else np.ones(len(T)); w = w / w.mean()
        def mom(p): mu = p @ T / p.sum(); D = (T - mu) * np.sqrt(p)[:, None]; return mu, D.T @ D / p.sum()
        s.v = T.var(0).mean(); mu, C = mom(w); s.comp = [(1., mu, C)]
        if K > 1:
            P = gmm_labels(T, K, seed); cs = []
            for k in range(K):
                p = P[:, k] * w; n = P[:, k].sum()
                if n < 5: continue
                mk, Ck = mom(p); cs.append((n, mk, (n * Ck + tau * C) / (n + tau)))
            s.comp = cs
        s.tot = sum(c[0] for c in s.comp)
    def predict(s, Y, idx, sig):
        out = []; L = []
        for n, mu, C in s.comp:
            cf = cho_factor(C[np.ix_(idx, idx)] + sig * s.v * np.eye(len(idx)), lower=True); d = Y - mu[idx]; a = cho_solve(cf, d.T)
            out.append(mu + (C[:, idx] @ a).T); L.append(np.log(n / s.tot) - np.log(np.diag(cf[0])).sum() - .5 * (d.T * a).sum(0))
        L = np.array(L); p = np.exp(L - L.max(0)); p /= p.sum(0)
        R = sum(pk[:, None] * o for pk, o in zip(p, out)); R[:, idx] = Y
        return R

def comp_covs(T, K, seed=0, tau=30):
    """Within-class joint covariances (curve + max + min, relative units) and class weights."""
    P = gmm_labels(T, K, seed); Z = np.c_[T, T.max(1), T.min(1)]; w = 1 / rng_(T) ** 2; out = []; C0 = joint_cov(T)
    for k in range(K):
        p = P[:, k] * w; n = P[:, k].sum()
        if n < 5: continue
        mu = p @ Z / p.sum(); D = (Z - mu) * np.sqrt(p)[:, None]; out.append((n / len(T), (D.T @ D + tau * C0) / (n + tau)))
    return out
def design_mix(T, m, K=4, lp=0., la=0., alpha=.3, sig=1e-5, passes=5):
    """Greedy + swap: alpha * error of one pooled Gaussian + (1-alpha) * mean error if the class were known."""
    cs = [(alpha, joint_cov(T))] + [((1 - alpha) * a, C) for a, C in comp_covs(T, K)]; a = np.array([c[0] for c in cs]); C0 = np.array([c[1] for c in cs])
    W = np.r_[np.full(N, 1 / N), lp, la]; q = np.arange(len(a))
    down = lambda C, j: C - C[:, :, j, None] * C[:, None, j, :] / (C[:, j, j] + sig)[:, None, None]
    def best(C, S):
        s = (a[:, None] * np.einsum("t,ktj->kj", W, C[:, :, :N] ** 2) / (np.diagonal(C, axis1=1, axis2=2)[:, :N] + sig)).sum(0); s[S] = -1; return int(s.argmax())
    C = C0; S = []
    while len(S) < m: j = best(C, S); S.append(j); C = down(C, j)
    for _ in range(passes):
        old = sorted(S)
        for i in range(m):
            R = S[:i] + S[i + 1:]; C = C0
            for j in R: C = down(C, j)
            S[i] = best(C, R)
        if sorted(S) == old: break
    return np.sort(S)

def _fit_predict(T, Y, idx, K):
    """Noise variance chosen on 4 contiguous inner blocks of the training curves, then refit on all of them."""
    T = np.asarray(T, float); Y = np.asarray(Y, float); idx = np.asarray(idx); n = len(T); E = {g: np.empty(n) for g in SIG}
    for b in np.array_split(np.arange(n), 4):
        M = Gauss(T[np.setdiff1d(np.arange(n), b)], K)
        for g in SIG: E[g][b] = np.sqrt(((M.predict(T[np.ix_(b, idx)], idx, g) - T[b]) ** 2).mean(1)) / rng_(T[b])
    return Gauss(T, K).predict(Y, idx, min(SIG, key=lambda g: np.median(E[g])))
def positions(m, train): return design_mix(train, m, K=4, lp=.3, la=.1, alpha=.05)
def fit_predict(train, kept_values, idx): return _fit_predict(train, kept_values, idx, 8)
def positions2(m, train): return design(train, m, lp=.3, la=.1)
def fit_predict2(train, kept_values, idx): return _fit_predict(train, kept_values, idx, 1)
