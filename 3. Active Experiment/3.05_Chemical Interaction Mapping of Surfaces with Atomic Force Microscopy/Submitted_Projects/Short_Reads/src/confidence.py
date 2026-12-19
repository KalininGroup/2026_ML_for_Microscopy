"""P14: self-calibrated confidence for U, from measured data only.

Diagnosis (reports/selfcal): the per-layer GP standard deviations are roughly right
(standardised errors 0.75–1.6), but reconstruction errors on neighbouring far-field
layers are strongly correlated (r ≈ 0.85–1.0 without read noise). The SJ inversion
integrates them coherently, so independent per-layer Monte Carlo is ~4× too narrow.

Fix, no reference data involved:
  1. per layer, closed-form leave-one-out (LOO) residuals of the fitted GP at the
     measured sites, standardised by their LOO standard deviation;
  2. R = correlation of those standardised residuals across layers (shared sites),
     shrunk slightly towards the identity;
  3. correlated Monte Carlo: draw = mean + sd · (chol(R) ξ) per column → PCHIP → SJ;
  4. a whole-curve multiplier from the draws themselves: 95 % quantile over draws of
     max_z |U_draw − U| / σ_U.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import cho_solve, cholesky

from active_eval import invert, MEV
from gp_xy import kernel, predict, trend
from layered import layers


def loo_correlation(rows, variant="wide", shrink=0.05, min_length=None):
    """Cross-layer correlation of standardised LOO residuals; needs shared XY sites."""
    planes = layers(rows)
    xy = planes[0][1]
    if not all(np.array_equal(p[1], xy) for p in planes):
        raise ValueError("LOO correlation needs the same XY sites on every layer")
    obs = np.column_stack([p[2] for p in planes])
    _, _, fits = predict(xy, obs, xy[:1], variant, min_length)
    z = np.empty_like(obs)
    for k in range(obs.shape[1]):
        length, _, noise, var = fits[k]
        r = obs[:, k] - trend(xy, obs[:, k], False)[0]
        C = var * (kernel(xy, xy, length) + (noise + 1e-9) * np.eye(len(xy)))
        L = cholesky(C, lower=True)
        inv = cho_solve((L, True), np.eye(len(xy)))
        z[:, k] = (inv @ r) / np.diag(inv) * np.sqrt(np.diag(inv))
    loo_correlation.last_z = z                    # standardised LOO residual vectors (sites, layers)
    good = z.std(axis=0) > 0
    R = np.eye(obs.shape[1])
    R[np.ix_(good, good)] = np.corrcoef(z[:, good].T)
    R = (1 - shrink) * R + shrink * np.eye(len(R))
    w, v = np.linalg.eigh(R)
    R = (v * np.maximum(w, 1e-6)) @ v.T
    d = np.sqrt(np.diag(R))
    return R / np.outer(d, d), np.sqrt(np.mean(z ** 2, axis=0))


def band(h, mean, sd, R, native, params, n_mc=64, seed=0):
    """U mean, pointwise σ_U and whole-curve multiplier (meV) with correlated layer errors."""
    z = native[2]
    u = invert(z * 1e-10, PchipInterpolator(h, mean, axis=1)(z), *params)[1] / MEV
    Lr = np.linalg.cholesky(R)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_mc):
        xi = rng.standard_normal(mean.shape) @ Lr.T
        draw = mean + sd * xi
        draws.append(invert(z * 1e-10, PchipInterpolator(h, draw, axis=1)(z), *params)[1] / MEV)
    draws = np.stack(draws)
    s = draws.std(axis=0)
    ratio = np.abs(draws - u) / np.maximum(s, 1e-12)
    curve = float(np.quantile(ratio.max(axis=2), 0.95))
    return u, s, curve


def bootstrap_band(h, mean, sd, zvec, native, params, n_mc=64, seed=0):
    """Like ``band`` but each draw uses a resampled measured site's whole standardised LOO
    residual vector across layers: keeps the empirical cross-layer dependence and the
    per-layer miscalibration (rms z ≠ 1). Measured data only."""
    z = native[2]
    u = invert(z * 1e-10, PchipInterpolator(h, mean, axis=1)(z), *params)[1] / MEV
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_mc):
        pick = zvec[rng.integers(0, len(zvec), len(mean))]           # (columns, layers)
        sign = rng.choice([-1.0, 1.0], size=(len(mean), 1))          # symmetrise
        draw = mean + sd * pick * sign
        draws.append(invert(z * 1e-10, PchipInterpolator(h, draw, axis=1)(z), *params)[1] / MEV)
    draws = np.stack(draws)
    s = np.sqrt(np.mean((draws - u) ** 2, axis=0))
    ratio = np.abs(draws - u) / np.maximum(s, 1e-12)
    curve = float(np.quantile(ratio.max(axis=2), 0.95))
    return u, s, curve



def column_holdout_scale(rows, native, params, folds=4, n_mc=32, seed=0, footprint=0.0):
    """P19: data-only band calibration from held-out measured columns.

    Every measured XY site is a full Δf curve over all layers, i.e. an observed U curve
    (PCHIP + SJ of the readings) with only read noise in it. Hold out 1/folds of the sites
    (checkerboard-like split), rebuild the rest, predict U and its P14 band at the held-out
    sites, and record max_z |U_pred − U_obs| / σ_U. The 95 % quantile is the whole-curve
    multiplier for the full-data band. Read noise in U_obs and the thinner training grid
    both make this conservative, never optimistic.
    """
    from pipeline import reconstruct
    z = native[2]
    planes = layers(rows)
    h = np.array([p[0] for p in planes])
    xy = planes[0][1]
    obs = np.column_stack([p[2] for p in planes])
    u_obs = invert(z * 1e-10, PchipInterpolator(h, obs, axis=1)(z), *params)[1] / MEV
    # Fold label from the site's grid index, so the training set stays spread out.
    iy = np.unique(xy[:, 0], return_inverse=True)[1]
    ix = np.unique(xy[:, 1], return_inverse=True)[1]
    label = (iy % 2) * 2 + (ix % 2) if folds == 4 else (iy + ix) % folds
    ratios_curve, ratios_point = [], []
    for f in range(folds):
        test = label.ravel() == f
        keep = np.isin(rows[:, 2], h)
        train_rows = np.vstack([np.column_stack([xy[~test], np.full((~test).sum(), hh), obs[~test, k],
                                                 np.zeros((~test).sum()), np.zeros((~test).sum())])
                                for k, hh in enumerate(h)])
        _, mean, sd = reconstruct(train_rows, xy[test], footprint=footprint)
        R, _ = loo_correlation(train_rows)
        u, s, _ = band(h, mean, sd, R, native, params, n_mc=n_mc, seed=seed + f)
        r = np.abs(u - u_obs[test]) / np.maximum(s, 1e-12)
        ratios_curve.append(r.max(axis=1))
        ratios_point.append(r.ravel())
    return (float(np.quantile(np.concatenate(ratios_curve), 0.95)),
            float(np.quantile(np.concatenate(ratios_point), 0.95)))


def z_interp_floor(h, mean, native, params):
    """P19: data-only Z-interpolation error of U, |U(PCHIP) − U(linear)| per point (meV).

    The GP band only covers lateral reconstruction and read noise. Between the 16 layers
    the Δf curve is interpolated; two reasonable interpolants bracket that error.
    """
    z = native[2]
    up = invert(z * 1e-10, PchipInterpolator(h, mean, axis=1)(z), *params)[1] / MEV
    lin = np.stack([np.interp(z, h, m) for m in mean])
    ul = invert(z * 1e-10, lin, *params)[1] / MEV
    return np.abs(up - ul)


def robust_band(rows, query, native, params, n_mc=64, seed=0):
    """P19b: the default data-only potential band.

    Lateral GP with a length floor ≥ z (footprint prior), cross-layer LOO-correlated
    Monte Carlo (P14), plus the Z-interpolation term, added in quadrature. Returns
    U (meV), whole-curve half-width (meV) and pointwise 95 % half-width (meV).
    """
    from pipeline import reconstruct
    hs = np.array([p[0] for p in layers(rows)])
    h, mean, sd = reconstruct(rows, query, footprint=1.0)
    R, _ = loo_correlation(rows, min_length=hs)
    u, s, k = band(h, mean, sd, R, native, params, n_mc=n_mc, seed=seed)
    zf = z_interp_floor(h, mean, native, params)
    return u, np.sqrt((k * s) ** 2 + zf ** 2), np.sqrt((1.96 * s) ** 2 + zf ** 2)
