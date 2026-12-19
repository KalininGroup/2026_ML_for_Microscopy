"""Estimate covariance from complementary masks on 512 pilot curves."""

import numpy as np

from .sampling import protected


def reveal(x, ids, seed):
    if len(ids) != 512 or x.shape[1] % 2:
        raise ValueError("Use 512 pilots with even width")
    rng = np.random.default_rng(seed)
    n = x.shape[1]
    groups = []
    mask = np.zeros((len(ids), n), bool)
    for chunk in np.array_split(rng.permutation(len(ids)), 16):
        a = rng.permutation(n)
        for i, j in zip(np.split(chunk, 2), np.split(a, 2)):
            mask[np.ix_(i, j)] = True
            groups.append((i, np.sort(j)))
    assert np.all(mask.sum(0) == 256) and np.all(mask.sum(1) == n // 2)
    y = np.full(mask.shape, np.nan)
    i, j = np.where(mask)
    y[i, j] = x[ids[i], j]
    return y, groups


def regularize(C, level=0.0001):
    return C + np.eye(len(C)) * level * np.trace(C) / len(C)


def estimate(y, groups, P, steps=15):
    mu = np.nanmean(y, axis=0)
    n = len(mu)
    assert np.isfinite(mu).all() and np.isnan(y).sum() * 2 == y.size
    r = np.nan_to_num(y - mu)
    M = np.isfinite(y).astype(float)
    cnt = M.T @ M
    if cnt.min() == 0:
        raise ValueError("Some pairs were never observed. Change the seed.")
    raw = (r.T @ r) / cnt
    eig, V = np.linalg.eigh(raw)
    C = (V * np.maximum(eig, 0)) @ V.T
    strength = np.mean(np.diag(raw))
    if strength <= 1e-20:
        raise ValueError("Pilots need variation")
    C = 0.65 * C + 0.35 * P * strength
    for step in range(steps + 1):
        C = regularize(C, 0.001)
        fill = np.zeros_like(y)
        extra = np.zeros_like(C)
        for rows, a in groups:
            q = np.setdiff1d(np.arange(n), a)
            B = np.linalg.solve(C[np.ix_(a, a)], C[np.ix_(a, q)])
            v = y[np.ix_(rows, a)]
            fill[np.ix_(rows, a)] = v
            fill[np.ix_(rows, q)] = (v - mu[a]) @ B + mu[q]
            extra[np.ix_(q, q)] += len(rows) * (C[np.ix_(q, q)] - C[np.ix_(q, a)] @ B)
        if step == steps:
            break
        mu = fill.mean(0)
        C = ((fill - mu).T @ (fill - mu) + extra) / len(fill)
        C = 0.5 * (C + C.T)
    assert np.isfinite(fill).all() and np.linalg.eigvalsh(C).min() > 0
    return mu, C, fill


def choose(C, fill):
    k = len(C) // 2
    anchors = protected(fill)[:k]
    chosen = []
    R = C.copy()
    for j in range(k):
        if j < len(anchors):
            u = anchors[j]
        else:
            gain = (R * R).sum(0) / np.maximum(np.diag(R), 1e-12)
            gain[chosen] = -np.inf
            u = int(np.argmax(gain))
        chosen.append(u)
        R -= np.outer(R[:, u], R[u]) / R[u, u]
    assert len(set(chosen)) == k
    return np.sort(chosen)


def mapfit(mu, C, a):
    q = np.setdiff1d(np.arange(len(mu)), a)
    B = np.linalg.solve(regularize(C)[np.ix_(a, a)], C[np.ix_(a, q)])
    return q, B, mu[q] - mu[a] @ B


def fit_sparse(y, g):
    mu, C, f = estimate(y, g, np.eye(y.shape[1]))
    a = choose(C, f)
    q, B, b = mapfit(mu, C, a)
    return a, q, B, b, f
