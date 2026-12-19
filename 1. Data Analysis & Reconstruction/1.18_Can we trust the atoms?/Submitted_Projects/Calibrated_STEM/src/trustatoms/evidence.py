"""Raw-data evidence for candidate atomic columns (the core of the trust layer).

Given candidate positions p_k (from raw and/or enhanced images), the *raw* image is modelled
as a linear superposition

    I(x) = B(x) + sum_k A_k * G(x - p_k; s),

where G is a unit-height isotropic Gaussian probe/column profile of width ``s`` and B is a
smooth background spanned by a coarse grid of broad Gaussians. With positions fixed this is
linear in (A, B): a weighted least-squares fit with Poisson-Gaussian weights
1/var(x), var = g*I + c (gain estimated from the image) gives

* A_k and its standard error sigma_k -> conditional evidence z_k = A_k / sigma_k: a
  generalised likelihood-ratio statistic for "column k is present" *given all other
  candidates*. A column invented by an enhancer between two real columns gets low z because
  its neighbours already explain the data; a column erased by an enhancer keeps a high z.
* the Cramer-Rao lower bound on each column's position, from the Fisher information of the
  same model (amplitude fixed at its estimate): a physically motivated localisation
  uncertainty that grows with noise and shrinks with column brightness.
* standardised residuals (I - model)/sqrt(var): a data-consistency map; the local
  chi-square around each column tests whether the model (hence the enhanced image's
  columns) is consistent with the raw counts.

No labels are used anywhere in this module.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from .denoisers import estimate_gain


def background_basis(shape, step=24.0, width=None):
    h, w = shape
    width = width or step
    cy = np.arange(-step / 2, h + step / 2 + 1e-9, step)
    cx = np.arange(-step / 2, w + step / 2 + 1e-9, step)
    yy, xx = np.mgrid[:h, :w]
    basis = [np.ones(shape)]
    for y0 in cy:
        for x0 in cx:
            basis.append(np.exp(-((yy - y0) ** 2 + (xx - x0) ** 2) / (2 * width**2)))
    return np.stack([b.ravel() for b in basis], 1)


_BASIS_CACHE = {}


def _basis(shape):
    if shape not in _BASIS_CACHE:
        _BASIS_CACHE[shape] = background_basis(shape)
    return _BASIS_CACHE[shape]


def column_design(shape, xy, s):
    h, w = shape
    if len(xy) == 0:
        return np.empty((h * w, 0))
    # separable Gaussian: G[(y, x), k] = gy[y, k] * gx[x, k]
    gx = np.exp(-((np.arange(w)[:, None] - xy[None, :, 0]) ** 2) / (2 * s**2)).astype(np.float32)
    gy = np.exp(-((np.arange(h)[:, None] - xy[None, :, 1]) ** 2) / (2 * s**2)).astype(np.float32)
    return (gy[:, None, :] * gx[None, :, :]).reshape(h * w, -1).astype(np.float64)


def fit_amplitudes(image, xy, s, var):
    """Weighted LS for column amplitudes + smooth background. Returns dict."""
    image = np.asarray(image, float)
    shape = image.shape
    G = column_design(shape, xy, s)
    B = _basis(shape)
    X = np.concatenate([G, B], 1)
    wts = 1.0 / np.maximum(var.ravel(), 1e-12)
    sw = np.sqrt(wts)
    Xw = X * sw[:, None]
    yw = image.ravel() * sw
    XtX = Xw.T @ Xw
    XtX[np.diag_indices_from(XtX)] += 1e-8 * np.trace(XtX) / len(XtX)
    try:
        cov = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(XtX)
    beta = cov @ (Xw.T @ yw)
    model = X @ beta
    k = len(xy)
    return {
        "amp": beta[:k],
        "amp_se": np.sqrt(np.maximum(np.diag(cov)[:k], 1e-30)),
        "model": model.reshape(shape),
        "background": (B @ beta[k:]).reshape(shape),
    }


def estimate_width(image, xy, var, grid=(1.2, 1.6, 2.0, 2.4, 2.8, 3.4, 4.0)):
    """Column width s minimising the weighted residual of the joint linear model."""
    if len(xy) < 3:
        return 2.0
    best, best_s = np.inf, grid[0]
    for s in grid:
        fit = fit_amplitudes(image, xy, s, var)
        chi2 = (((image - fit["model"]) ** 2) / var).sum()
        if chi2 < best:
            best, best_s = chi2, s
    return float(best_s)


def crlb(xy, amp, s, var):
    """Cramer-Rao bound (px) on x and y for each column given the fitted model."""
    h, w = var.shape
    out = np.full(len(xy), np.nan)
    r = int(np.ceil(3 * s))
    oy, ox = np.mgrid[-r : r + 1, -r : r + 1]
    for k, (x0, y0) in enumerate(xy):
        cx, cy = int(round(x0)), int(round(y0))
        yy = np.clip(cy + oy, 0, h - 1)
        xx = np.clip(cx + ox, 0, w - 1)
        dx, dy = xx - x0, yy - y0
        g = np.exp(-(dx**2 + dy**2) / (2 * s**2))
        a = max(amp[k], 1e-12)
        gx = a * g * dx / s**2
        gy = a * g * dy / s**2
        v = var[yy, xx]
        jxx, jyy, jxy = (gx * gx / v).sum(), (gy * gy / v).sum(), (gx * gy / v).sum()
        det = jxx * jyy - jxy**2
        if det <= 0:
            continue
        # sqrt of mean of the two marginal variances: isotropic 1-sigma radius per axis
        out[k] = np.sqrt(0.5 * (jyy + jxx) / det)
    return out


def variance_map(raw, floor_frac=0.1):
    """Poisson-Gaussian variance g*I_smooth + c with a floor.

    The floor (a fraction of the median variance over signal pixels) stops exactly-zero
    background pixels (common in procedural images, clipped detectors) from receiving
    near-infinite weight.
    """
    g, c = estimate_gain(raw)
    smooth = np.maximum(gaussian_filter(np.asarray(raw, float), 1.5), 0)
    var = g * smooth + c
    ref = np.median(var[smooth > np.percentile(smooth, 50)])
    return np.maximum(var, floor_frac * ref)


TILE, MARGIN, MAX_DIRECT = 128, 16, 192


def raw_evidence(raw, xy, s=None, var=None):
    """Conditional evidence, CRLB and local chi-square for candidate columns on raw data.

    Images larger than MAX_DIRECT px are processed in overlapping tiles (post-freeze
    scalability extension; the code path for <= 192 px images is unchanged).
    """
    raw = np.asarray(raw, float)
    xy = np.asarray(xy, float).reshape(-1, 2)
    if max(raw.shape) > MAX_DIRECT:
        return _tiled_evidence(raw, xy, s, var)
    return _direct_evidence(raw, xy, s, var)


def _tiled_evidence(raw, xy, s, var):
    if var is None:
        var = variance_map(raw)
    h, w = raw.shape
    n = len(xy)
    z = np.zeros(n); amp = np.zeros(n); se = np.ones(n); cr = np.full(n, np.nan); chi = np.zeros(n); bg = np.zeros(n)
    model = np.zeros_like(raw); chi_map = np.zeros_like(raw); resid = np.zeros_like(raw)
    if s is None:  # one global width from the central tile
        cy, cx = max(0, h // 2 - TILE // 2), max(0, w // 2 - TILE // 2)
        sl = (slice(cy, cy + TILE), slice(cx, cx + TILE))
        m = (xy[:, 1] >= cy) & (xy[:, 1] < cy + TILE) & (xy[:, 0] >= cx) & (xy[:, 0] < cx + TILE)
        s = estimate_width(raw[sl], xy[m] - [cx, cy], var[sl])
    for y0 in range(0, h, TILE):
        for x0 in range(0, w, TILE):
            ya, yb = max(0, y0 - MARGIN), min(h, y0 + TILE + MARGIN)
            xa, xb = max(0, x0 - MARGIN), min(w, x0 + TILE + MARGIN)
            inwin = (xy[:, 0] >= xa) & (xy[:, 0] < xb) & (xy[:, 1] >= ya) & (xy[:, 1] < yb)
            core = inwin & (xy[:, 0] >= x0) & (xy[:, 0] < x0 + TILE) & (xy[:, 1] >= y0) & (xy[:, 1] < y0 + TILE)
            sub = _direct_evidence(raw[ya:yb, xa:xb], xy[inwin] - [xa, ya], s, var[ya:yb, xa:xb])
            keep = core[inwin]
            idx = np.where(core)[0]
            z[idx] = sub["z"][keep]; amp[idx] = sub["amp"][keep]; se[idx] = sub["amp_se"][keep]
            cr[idx] = sub["crlb"][keep]; chi[idx] = sub["chi_local"][keep]; bg[idx] = sub["background"][keep]
            cy0, cx0 = y0 - ya, x0 - xa
            ty, tx = min(TILE, h - y0), min(TILE, w - x0)
            model[y0:y0 + ty, x0:x0 + tx] = sub["model"][cy0:cy0 + ty, cx0:cx0 + tx]
            chi_map[y0:y0 + ty, x0:x0 + tx] = sub["chi_map"][cy0:cy0 + ty, cx0:cx0 + tx]
            resid[y0:y0 + ty, x0:x0 + tx] = sub["resid_map"][cy0:cy0 + ty, cx0:cx0 + tx]
    return {"z": z, "amp": amp, "amp_se": se, "crlb": cr, "chi_local": chi, "background": bg, "width": s,
            "resid_map": resid, "chi_map": chi_map, "model": model, "var": var}


def _direct_evidence(raw, xy, s=None, var=None):
    if var is None:
        var = variance_map(raw)
    if s is None:
        s = estimate_width(raw, xy, var)
    fit = fit_amplitudes(raw, xy, s, var)
    z = fit["amp"] / fit["amp_se"]
    sig = crlb(xy, fit["amp"], s, var)
    resid = (raw - fit["model"]) / np.sqrt(var)
    chi_map = gaussian_filter(resid**2, max(1.0, s))
    if len(xy):
        iy = np.clip(np.round(xy[:, 1]).astype(int), 0, raw.shape[0] - 1)
        ix = np.clip(np.round(xy[:, 0]).astype(int), 0, raw.shape[1] - 1)
        chi_local = chi_map[iy, ix]
        bg_at = fit["background"][iy, ix]
    else:
        chi_local = bg_at = np.empty(0)
    return {
        "z": z,
        "amp": fit["amp"],
        "amp_se": fit["amp_se"],
        "crlb": sig,
        "chi_local": chi_local,
        "background": bg_at,
        "width": s,
        "resid_map": resid,
        "chi_map": chi_map,
        "model": fit["model"],
        "var": var,
    }
