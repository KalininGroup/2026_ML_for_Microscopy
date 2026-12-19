"""Birth-death HMM for 2D Brownian steps, vectorized over sequences (numpy).

state k (0..K-1) = mobility level, ordered fast -> slow. Emission of a step (dx, dy):
isotropic Gaussian with per-axis variance s2[k]  (s2 = 2*D*dt + noise term).
"""
import numpy as np


def pad(r2, lens):
    T, S = int(lens.max()), len(lens)
    R = np.full((T, S), np.nan)
    idx = np.repeat(np.arange(S), lens); t = np.concatenate([np.arange(l) for l in lens])
    R[t, idx] = r2
    return R, t, idx


def emis(R, s2):
    # log density of isotropic 2D Gaussian evaluated via r2; NaN (padding) -> 0
    L = -np.log(2 * np.pi * s2)[None, None, :] - R[..., None] / (2 * s2[None, None, :])
    return np.where(np.isnan(R)[..., None], 0.0, L)


def forward_backward(R, s2, A, pi):
    T, S = R.shape; K = len(s2)
    logB = emis(R, s2)
    mask = ~np.isnan(R)
    B = np.exp(logB - logB.max(2, keepdims=True)); off = logB.max(2)
    alpha = np.zeros((T, S, K)); c = np.ones((T, S))
    a = pi[None, :] * B[0]; c[0] = a.sum(1); alpha[0] = a / c[0][:, None]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[t]
        ct = a.sum(1)
        m = mask[t]
        alpha[t] = np.where(m[:, None], a / np.where(m, ct, 1)[:, None], alpha[t - 1])
        c[t] = np.where(m, ct, 1.0)
    beta = np.ones((T, S, K))
    xi = np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        m = mask[t + 1]
        bb = (B[t + 1] * beta[t + 1]) @ A.T / c[t + 1][:, None]
        beta[t] = np.where(m[:, None], bb, beta[t + 1])
        x = alpha[t][:, :, None] * A[None] * (B[t + 1] * beta[t + 1])[:, None, :] / c[t + 1][:, None, None]
        xi += x[m].sum(0)
    gamma = alpha * beta
    gamma /= gamma.sum(2, keepdims=True)
    ll = (np.log(c) + np.where(mask, off, 0)).sum()
    return gamma, xi, ll, mask


def make_batches(r2, lens, size=128):
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    order = np.argsort(lens)
    batches = []
    for b in range(0, len(order), size):
        ids = order[b:b + size]
        L = lens[ids]
        T = int(L.max()); R = np.full((T, len(ids)), np.nan)
        rows, cols, src = [], [], []
        for j, i in enumerate(ids):
            R[:L[j], j] = r2[starts[i]:starts[i] + L[j]]
            rows.append(np.arange(L[j])); cols.append(np.full(L[j], j)); src.append(np.arange(starts[i], starts[i] + L[j]))
        batches.append((R, np.concatenate(rows), np.concatenate(cols), np.concatenate(src)))
    return batches


def fit(r2, lens, K, n_iter=80, tol=1e-5, s2_init=None, start_fast=0.8, birth_death=True, batches=None):
    batches = batches or make_batches(r2, lens)
    v = np.mean(r2) / 2
    s2 = np.array(s2_init, float) if s2_init is not None else v * 2.0 * np.geomspace(1, 0.15, K)
    A = np.eye(K) * 0.94
    for i in range(K):
        nb = [j for j in (i - 1, i + 1) if 0 <= j < K] if birth_death else [j for j in range(K) if j != i]
        for j in nb: A[i, j] = 0.06 / len(nb)
        if K == 1: A[i, i] = 1
    pi = np.full(K, (1 - start_fast) / max(K - 1, 1)); pi[0] = start_fast if K > 1 else 1
    prev = -np.inf
    for it in range(n_iter + 1):
        num = np.zeros(K); den = np.zeros(K); XI = np.zeros((K, K)); g0 = np.zeros(K); ll = 0.0
        post = np.zeros((len(r2), K))
        for R, rr, cc, src in batches:
            g, xi, l, mask = forward_backward(R, s2, A, pi)
            w = g[rr, cc]; post[src] = w
            num += (w * r2[src][:, None]).sum(0); den += w.sum(0)
            XI += xi; g0 += g[0].sum(0); ll += l
        if it == n_iter or (it > 0 and ll - prev < tol * abs(ll)):
            break
        prev = ll
        s2 = np.maximum(num / (2 * den), 1e-6)
        A = XI / XI.sum(1, keepdims=True)
        pi = g0 / g0.sum()
    order = np.argsort(-s2)
    inv = np.empty(K, int); inv[order] = np.arange(K)
    return dict(s2=s2[order], A=A[np.ix_(order, order)], pi=pi[order], ll=ll, post=post[:, order], iters=it,
                batches=batches)


def viterbi_all(r2, fitres):
    s2, A, pi = fitres["s2"], fitres["A"], fitres["pi"]
    out = np.zeros(len(r2), dtype=np.int16)
    for R, rr, cc, src in fitres["batches"]:
        path = viterbi(R, s2, A, pi)
        out[src] = path[rr, cc]
    return out


def viterbi(R, s2, A, pi):
    T, S = R.shape; K = len(s2)
    logB = emis(R, s2); logA = np.log(np.maximum(A, 1e-300)); mask = ~np.isnan(R)
    d = np.log(np.maximum(pi, 1e-300))[None] + logB[0]
    bp = np.zeros((T, S, K), dtype=np.int16)
    for t in range(1, T):
        cand = d[:, :, None] + logA[None]
        best = cand.argmax(1); nd = cand.max(1) + logB[t]
        m = mask[t]
        bp[t] = np.where(m[:, None], best, np.arange(K)[None, :])
        d = np.where(m[:, None], nd, d)
    path = np.zeros((T, S), dtype=np.int16); path[-1] = d.argmax(1)
    for t in range(T - 2, -1, -1):
        path[t] = bp[t + 1][np.arange(S), path[t + 1]]
    return path
