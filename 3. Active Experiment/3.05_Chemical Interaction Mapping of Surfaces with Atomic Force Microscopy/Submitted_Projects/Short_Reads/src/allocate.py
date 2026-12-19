"""P12 planning: decide points and dwell per layer from a short coarse scan.

Objective (to minimise): expected potential error
    E = mean_z  Σ_k  W[z,k]² · v_k(n_k, t_k)
  W[z,k]  — response of U(z) (SJ inversion after Z PCHIP) to a unit Δf error on layer k;
            computed once from the physics, no data needed. Far layers feed every U below
            them, so their W is large over most of z.
  v_k     — average GP posterior variance of the layer-k plane for an n_k×n_k grid with
            per-site dwell t_k, using the per-height signal variance, length scale,
            texture variance (does not average with dwell) and read-noise variance
            (∝ 1/t) estimated from the coarse scan.
Greedy marginal allocation under the time budget: start every layer at the cheapest
option, then repeatedly take the upgrade with the largest error drop per second.
"""
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import cho_solve, cholesky

from active_eval import invert, MEV
from gp_xy import kernel, predict

GRIDS = (6, 8, 12, 16, 24, 32)
DWELLS = (1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2)
SIZE = 19.9


def sensitivity(heights, z, params, zstep=10):
    """W (len(z[::zstep]), K): U response in meV to +1 Hz on one layer."""
    base = np.zeros((len(heights), len(heights)))
    np.fill_diagonal(base, 1.0)
    f = PchipInterpolator(heights, base, axis=1)(z)
    u = invert(z * 1e-10, f, *params)[1] / MEV
    return u[:, ::zstep].T


@lru_cache(maxsize=4096)
def unit_variance(n, length, ratio, nq=256):
    """Mean posterior variance of a unit-variance Matérn-3/2 GP on an n×n grid, noise ratio.

    Includes the generalised-least-squares variance of the unknown constant mean,
    1 / (1ᵀ (K + rI)⁻¹ 1). For noise-dominated far-field planes this term — how well
    the plane's level is pinned down by averaging — is what integrates into U.
    """
    g = np.linspace(0, SIZE, n)
    x = np.array(np.meshgrid(g, g, indexing="ij")).reshape(2, -1).T
    q = np.random.default_rng(0).uniform(0, SIZE, (nq, 2))
    L = cholesky(kernel(x, x, length) + (ratio + 1e-9) * np.eye(len(x)), lower=True)
    c = kernel(q, x, length)
    v = cho_solve((L, True), c.T)
    one = cho_solve((L, True), np.ones(len(x)))
    mean_var = 1.0 / float(np.sum(one))
    # Universal-kriging variance: latent term plus mean term with its spatial leverage.
    lever = 1 - c @ one
    return float(np.mean(np.maximum(1 - np.sum(c.T * v, axis=0), 0) + lever ** 2 * mean_var))


def plane_variance(n, t, p):
    """Posterior variance of the smooth plane for grid n, dwell t, height profile p."""
    noise = p["texture"] + p["read"] * p["t_ref"] / t
    ratio = noise / max(p["signal"], 1e-30)
    # Round to keep the cache small; variance is smooth in both.
    return p["signal"] * unit_variance(n, round(float(p["length"]), 2), float(f"{ratio:.2g}"))


def estimate(coarse, repeats, t_ref):
    """Per coarse height: signal, texture, read noise, length. coarse: {z: (xy, v)}.

    repeats: {z: (v1, v2)} two independent estimates at the same sites, dwell t_ref.
    """
    out = {}
    for h, (xy, v) in coarse.items():
        _, _, fit = predict(xy, v[:, None], xy[:1], "wide")
        length, _, ratio, var = fit[0]
        a, b = repeats[h]
        read = float(np.mean((a - b) ** 2) / 2)
        out[h] = dict(signal=float(var), noise=float(ratio * var), read=read,
                      length=float(length), t_ref=t_ref)
    reads = np.median([p["read"] for p in out.values()])
    for p in out.values():
        p["read"] = float(reads)
        p["texture"] = max(p["noise"] - p["read"], 0.0)
    return out


def profiles(est, heights):
    """Interpolate the coarse estimates to every layer height (log space, flat outside)."""
    hs = np.array(sorted(est))
    out = []
    for h in heights:
        p = {}
        for key in ("signal", "texture", "length"):
            vals = np.array([max(est[k][key], 1e-30) for k in hs])
            p[key] = float(np.exp(np.interp(h, hs, np.log(vals))))
        p["read"] = est[hs[0]]["read"]
        p["t_ref"] = est[hs[0]]["t_ref"]
        out.append(p)
    return out


def plan(heights, profs, W, seconds, grids=GRIDS, dwells=DWELLS):
    """Greedy allocation. Returns list of (n, dwell) per layer and the predicted objective."""
    K = len(heights)
    w2 = np.mean(W ** 2, axis=0)                  # (K,) mean over z of W²
    options = [(n, t) for n in grids for t in dwells]

    def cost(o):
        return o[0] ** 2 * o[1]

    def err(k, o):
        return w2[k] * plane_variance(o[0], o[1], profs[k])

    choice = [min(options, key=lambda o: (cost(o), err(k, o))) for k in range(K)]
    spent = sum(cost(o) for o in choice)
    if spent > seconds:
        raise ValueError("budget too small for the cheapest plan")
    while True:
        best = None
        for k in range(K):
            e0, c0 = err(k, choice[k]), cost(choice[k])
            for o in options:
                dc = cost(o) - c0
                if dc <= 0 or spent + dc > seconds:
                    continue
                gain = (e0 - err(k, o)) / dc
                if gain > 0 and (best is None or gain > best[0]):
                    best = (gain, k, o, dc)
        if best is None:
            break
        _, k, o, dc = best
        choice[k] = o
        spent += dc
    return choice, float(sum(err(k, o) for k, o in enumerate(choice))), spent
