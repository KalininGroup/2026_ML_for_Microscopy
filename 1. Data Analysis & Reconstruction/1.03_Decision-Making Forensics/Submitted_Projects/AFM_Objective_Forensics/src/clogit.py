"""Conditional logit (McFadden 1974) over the offered menu, with ridge penalty,
bootstrap intervals, Wilson intervals and the baselines we compare against."""
import numpy as np
from scipy.optimize import minimize


def nll(w, X, y, lam):
    """X: (n, J, F) standardised features; y: (n,) chosen index."""
    u = X @ w
    u = u - u.max(axis=1, keepdims=True)
    ll = u[np.arange(len(y)), y] - np.log(np.exp(u).sum(axis=1))
    p = np.exp(u) / np.exp(u).sum(axis=1, keepdims=True)
    g = (X[np.arange(len(y)), y] - (p[:, :, None] * X).sum(axis=1)).sum(axis=0)
    return -ll.sum() + lam * w @ w, -g + 2 * lam * w


def fit(X, y, lam=1.0, w0=None):
    F = X.shape[2]
    w0 = np.zeros(F) if w0 is None else w0
    r = minimize(nll, w0, args=(X, y, lam), jac=True, method='L-BFGS-B',
                 options=dict(maxiter=500))
    return r.x


def loglik(w, X, y):
    u = X @ w
    u = u - u.max(axis=1, keepdims=True)
    return float((u[np.arange(len(y)), y] - np.log(np.exp(u).sum(axis=1))).sum())


def predict_top(w, X, k=1):
    u = X @ w
    return np.argsort(-u, axis=1)[:, :k]


def accuracy(w, X, y, k=1):
    top = predict_top(w, X, k)
    return float(np.mean([y[i] in top[i] for i in range(len(y))]))


def standardise(Xtr, Xte_list):
    m = Xtr.reshape(-1, Xtr.shape[2]).mean(0)
    s = Xtr.reshape(-1, Xtr.shape[2]).std(0)
    s[s == 0] = 1.0
    return (Xtr - m) / s, [(X - m) / s for X in Xte_list]


def pick_lambda(X, y, lams=(0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0), folds=5, seed=0):
    """K-fold CV on training decisions, scored by held-out log-likelihood."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    parts = np.array_split(idx, folds)
    best, bestll = lams[0], -np.inf
    for lam in lams:
        tot = 0.0
        for f in range(folds):
            te = parts[f]; tr = np.concatenate([parts[g] for g in range(folds) if g != f])
            w = fit(X[tr], y[tr], lam)
            tot += loglik(w, X[te], y[te])
        if tot > bestll:
            bestll, best = tot, lam
    return best, bestll


def bootstrap_weights(X, y, lam, n_boot=400, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, X.shape[2]))
    n = len(y)
    for b in range(n_boot):
        s = rng.integers(0, n, n)
        out[b] = fit(X[s], y[s], lam)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def best_single_feature(Xtr, ytr):
    """Baseline: the one feature whose menu argmax (or argmin) best fits training."""
    best = (None, 0, -1)
    for f in range(Xtr.shape[2]):
        for sgn in (1, -1):
            hits = int(((sgn * Xtr[:, :, f]).argmax(axis=1) == ytr).sum())
            if hits > best[2]:
                best = (f, sgn, hits)
    return best


def single_feature_acc(f, sgn, X, y):
    return float(((sgn * X[:, :, f]).argmax(axis=1) == y).mean())


def cv_accuracy(X, y, lam, folds=5, seed=0):
    rng = np.random.default_rng(seed)
    parts = np.array_split(rng.permutation(len(y)), folds)
    hits = 0
    for f in range(folds):
        te = parts[f]; tr = np.concatenate([parts[g] for g in range(folds) if g != f])
        w = fit(X[tr], y[tr], lam)
        hits += int(round(accuracy(w, X[te], y[te]) * len(te)))
    return hits / len(y)


def forward_select(X, y, max_feats=4, lams=(0.1, 1.0, 10.0), folds=5, seed=0):
    """Greedy forward selection of features and penalty, scored by cross-validated
    top-1 accuracy on the TRAINING decisions only (the metric we report)."""
    chosen, best_score, best_lam = [], -1.0, lams[0]
    trail = []
    for _ in range(max_feats):
        cand = None
        for f in range(X.shape[2]):
            if f in chosen:
                continue
            for lam in lams:
                s = cv_accuracy(X[:, :, chosen + [f]], y, lam, folds, seed)
                if s > best_score + 1e-12:
                    best_score, cand, best_lam = s, f, lam
        if cand is None:
            break
        chosen.append(cand)
        trail.append({'added': int(cand), 'cv_acc': best_score, 'lam': best_lam})
    return chosen, best_lam, best_score, trail
