"""Edge-following interpolation across fully missing rows.

Between the two measured rows A (above) and B (below) of a gap, a monotone correspondence
x_A(i) <-> x_B(j) is found by dynamic time warping; in-between rows are interpolated along the
matched lines instead of straight down the column, so an oblique cell edge stays an edge instead of
becoming two faded copies.  When the two rows are identical or flat the match is the identity and the result is
exactly the per-column linear interpolation.  All gaps of a frame that share a band width are
aligned in one batched dynamic program.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def dtw_paths(fa, fb, mu, band):
    """Batched banded DTW.  fa, fb: (G,W,C) feature rows; mu: (G,) penalty of a horizontal or
    vertical step (diagonal steps are free); |i-j| <= band.  State (i, d), j = i + d.
    Returns a list of (i_path, j_path) index arrays, one per gap."""
    G, W, _ = fa.shape
    band = int(min(band, W - 1))
    nd = 2 * band + 1
    d = np.arange(-band, band + 1)
    j_idx = np.arange(W)[:, None] + d[None, :]                               # (W, nd)
    valid = (j_idx >= 0) & (j_idx < W)
    jc = np.clip(j_idx, 0, W - 1)
    c = ((fa[:, :, None, :] - fb[:, jc, :]) ** 2).sum(-1)                    # (G, W, nd)
    c = np.where(valid[None], c, np.inf)
    mu = np.asarray(mu, np.float64)[:, None]
    D = np.full((G, W, nd), np.inf)
    pen = np.arange(nd)[None, :] * mu
    # row 0: only d >= 0 exists, reached by horizontal steps
    c0 = np.where(np.isfinite(c[:, 0]), c[:, 0], 0.0)
    S0 = np.cumsum(np.where(d[None, :] >= 0, c0, 0.0), 1) + (pen - band * mu)
    D[:, 0] = np.where(d[None, :] >= 0, S0, np.inf)
    inf_col = np.full((G, 1), np.inf)
    for i in range(1, W):
        prev = D[:, i - 1]
        m = np.minimum(prev, np.concatenate([prev[:, 1:], inf_col], 1) + mu)  # diagonal, vertical
        fin = np.isfinite(c[:, i])
        ci = np.where(fin, c[:, i], 0.0)
        S = np.cumsum(ci, 1) + pen
        base = np.where(fin, m + ci - S, np.inf)
        D[:, i] = np.where(fin, S + np.minimum.accumulate(base, 1), np.inf)
    # vectorised backtracking from (W-1, d=0) to (0, d=0)
    gi = np.arange(G)
    i = np.full(G, W - 1)
    k = np.full(G, band)
    pi = np.empty((G, 2 * W + 2 * band + 2), int)
    pj = np.empty_like(pi)
    n = np.zeros(G, int)
    active = np.ones(G, bool)
    step = 0
    while active.any():
        j = i + k - band
        pi[:, step], pj[:, step] = i, j
        n = np.where(active, step + 1, n)
        active = active & ~((i == 0) & (j == 0))
        im, kp, km = np.maximum(i - 1, 0), np.minimum(k + 1, nd - 1), np.maximum(k - 1, 0)
        diag = np.where(i > 0, D[gi, im, k], np.inf)
        vert = np.where((i > 0) & (k + 1 < nd), D[gi, im, kp] + mu[:, 0], np.inf)
        hori = np.where((k - 1 >= 0) & (j > 0), D[gi, i, km] + mu[:, 0], np.inf)
        best = np.argmin(np.stack([diag, vert, hori]), 0)
        i = np.where(active, np.where(best == 2, i, i - 1), i)
        k = np.where(active, np.where(best == 0, k, np.where(best == 1, k + 1, k - 1)), k)
        step += 1
    return [(pi[g, :n[g]][::-1], pj[g, :n[g]][::-1]) for g in range(G)]


def _features(rows, sigma, wgrad):
    s = gaussian_filter1d(rows, sigma, axis=-1, mode="nearest")
    return np.stack([s, wgrad * np.gradient(s, axis=-1)], -1)


def warp_rows(obs, mask, min_gap=1, mu_rel=1.0, band_per_row=1.5, sigma=1.5, wgrad=3.0, max_band=60):
    """Fill every run of >= min_gap fully missing rows that has a fully measured row on both sides
    by edge-following interpolation.  Returns (filled, done); `done` marks the pixels it filled."""
    H, W = mask.shape
    rowmiss = mask.all(1)
    rowfull = ~mask.any(1)
    out = np.where(mask, 0.0, obs)
    done = np.zeros_like(mask)
    gaps = []
    y = 0
    while y < H:
        if not rowmiss[y]:
            y += 1
            continue
        y0 = y
        while y < H and rowmiss[y]:
            y += 1
        a, b, n = y0 - 1, y, y - y0
        if n >= min_gap and a >= 0 and b < H and rowfull[a] and rowfull[b]:
            gaps.append((a, b, n, int(min(max_band, max(2, np.ceil(band_per_row * (n + 1)))))))
    x = np.arange(W, dtype=np.float64)
    for band in sorted({g[3] for g in gaps}):
        grp = [g for g in gaps if g[3] == band]
        A = np.stack([out[g[0]] for g in grp])
        B = np.stack([out[g[1]] for g in grp])
        fa, fb = _features(A, sigma, wgrad), _features(B, sigma, wgrad)
        mu = mu_rel * (((fa - fb) ** 2).mean((1, 2)) * fa.shape[-1] + 1e-12)
        for (a, b, n, _), (pi, pj) in zip(grp, dtw_paths(fa, fb, mu, band)):
            va, vb = out[a][pi], out[b][pj]
            for r in range(n):
                t = (r + 1) / (n + 1)
                xp = (1 - t) * pi + t * pj
                vp = (1 - t) * va + t * vb
                ux, inv = np.unique(np.round(xp, 6), return_inverse=True)   # average duplicates
                out[a + 1 + r] = np.interp(x, ux, np.bincount(inv, vp) / np.bincount(inv))
            done[a + 1:b] = True
    return out, done


def cubic_correction(obs, mask, sigma=2.0):
    """Monotone-cubic (PCHIP) minus linear interpolation down the columns, computed on rows smoothed
    along the scan line so line noise does not turn into false slopes.  Non-zero only on fully
    missing rows; needs at least 4 fully measured rows."""
    from scipy.interpolate import PchipInterpolator
    H, W = mask.shape
    rowmiss = mask.all(1)
    good = np.where(~mask.any(1))[0]
    if not rowmiss.any() or len(good) < 4:
        return np.zeros(mask.shape)
    sm = gaussian_filter1d(np.where(mask, 0.0, obs)[good], sigma, axis=1, mode="nearest")
    y = np.arange(H)
    p = PchipInterpolator(good, sm, axis=0, extrapolate=False)(y)
    # linear interpolation of the same smoothed rows
    hi = np.clip(np.searchsorted(good, y), 1, len(good) - 1)
    lo = hi - 1
    t = np.clip((y - good[lo]) / (good[hi] - good[lo]), 0, 1)[:, None]
    lin = sm[lo] * (1 - t) + sm[hi] * t
    c = np.where(np.isfinite(p), p - lin, 0.0)
    c[~rowmiss] = 0.0
    return c
