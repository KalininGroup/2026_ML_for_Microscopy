"""Cramer-Rao lower bound on atom-column position precision.

Model per column: mu(x, y) = B + A * exp(-r^2 / (2 s^2)), with r measured from
(x0, y0), and pixel variance var = a*mu + b from the fitted Poisson-Gaussian
noise model. For scaled Poisson data this Fisher information is exact.

The bound says: no unbiased estimator can locate this column more precisely
than sqrt(CRLB), given the dose and contrast in this image. An achieved error
below the bound means the estimate is biased toward the reference, or the
reference itself is not ground truth.

Label-free: parameters come from the image and the detector's own output.
"""

import numpy as np
from scipy.ndimage import convolve, distance_transform_edt, gaussian_filter

from noise_confidence import _IMMERKAER, fit_noise_model

PATCH = 5  # half-width of the fitting / Fisher window (px)


def _patches(image, xy, half=PATCH):
    """Stacked patches (n, k, k) and offsets dx, dy from each column centre."""
    padded = np.pad(np.asarray(image, float), half, mode="reflect")
    xy = np.asarray(xy, float).reshape(-1, 2)
    rc = np.rint(xy[:, ::-1]).astype(int)
    rc[:, 0] = np.clip(rc[:, 0], 0, image.shape[0] - 1)
    rc[:, 1] = np.clip(rc[:, 1], 0, image.shape[1] - 1)
    k = np.arange(-half, half + 1)
    rows = rc[:, 0, None, None] + k[None, :, None]
    cols = rc[:, 1, None, None] + k[None, None, :]
    patches = padded[rows + half, cols + half]
    dx = cols - xy[:, 0, None, None]
    dy = rows - xy[:, 1, None, None]
    return patches, dx, dy


def _linear_fit(patches, dx, dy, s):
    """Vectorised least squares of patch = A*g + B for every column."""
    g = np.exp(-(dx**2 + dy**2) / (2 * s**2))
    n = g[0].size
    Sg, Sgg = g.sum((1, 2)), (g * g).sum((1, 2))
    Sp, Sgp = patches.sum((1, 2)), (g * patches).sum((1, 2))
    det = n * Sgg - Sg**2
    A = (n * Sgp - Sg * Sp) / det
    B = (Sgg * Sp - Sg * Sgp) / det
    resid = patches - A[:, None, None] * g - B[:, None, None]
    return A, B, (resid**2).sum((1, 2))


def fit_psf_width(image, xy, grid=np.arange(1.0, 4.01, 0.05)):
    """One PSF width per image by joint least squares over all columns."""
    patches, dx, dy = _patches(image, xy)
    costs = [_linear_fit(patches, dx, dy, s)[2].sum() for s in grid]
    return float(grid[int(np.argmin(costs))])


def column_crlb(image, xy, model=None, s=None):
    """Per-column CRLB on x and y (px^2), plus fitted amplitude and background."""
    image = np.asarray(image, float)
    xy = np.asarray(xy, float).reshape(-1, 2)
    if model is None:
        model = fit_noise_model(image)
    a, b = model
    if s is None:
        s = fit_psf_width(image, xy)
    patches, DX, DY = _patches(image, xy)
    As, Bs, _ = _linear_fit(patches, DX, DY, s)
    rows = []
    for dx, dy, A, B in zip(DX, DY, As, Bs):
        A = max(A, 1e-12)
        r2 = dx**2 + dy**2
        g = np.exp(-r2 / (2 * s**2))
        mu = B + A * g
        var = np.maximum(a * mu + b, 1e-12)
        J = np.stack(
            [A * g * dx / s**2, A * g * dy / s**2, g, np.ones_like(g), A * g * r2 / s**3],
            axis=-1,
        ).reshape(-1, 5)
        F = J.T @ (J / var.ravel()[:, None])
        try:
            cov = np.linalg.inv(F)
            vx, vy = cov[0, 0], cov[1, 1]
        except np.linalg.LinAlgError:
            vx = vy = np.inf
        rows.append((vx, vy, A, B))
    out = np.array(rows).reshape(-1, 4)
    return {"var_x": out[:, 0], "var_y": out[:, 1], "A": out[:, 2], "B": out[:, 3], "s": s, "model": model}


def truncated_rayleigh_mean(sigma, T=2.0):
    """E[r | r <= T] for isotropic 2D Gaussian error with per-axis sigma.

    The challenge only averages errors of matches within T px, so the bound
    must be truncated the same way before comparing.
    """
    sigma = np.asarray(sigma, float)
    r = np.linspace(0, T, 401)[None, :]
    s = sigma[..., None]
    pdf = r / s**2 * np.exp(-(r**2) / (2 * s**2))
    return np.trapezoid(r * pdf, r, axis=-1) / np.trapezoid(pdf, r, axis=-1)


def whiteness_ratio(image):
    """~1 for white noise; >1 if noise is spatially correlated (pre-smoothed).

    Compares the noise estimated on 2x2-binned pixels (x2) to the native one.
    """
    image = np.asarray(image, float)
    h, w = (image.shape[0] // 2) * 2, (image.shape[1] // 2) * 2
    binned = image[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))

    def sigma(im):
        e = convolve(im, _IMMERKAER, mode="reflect")[1:-1, 1:-1] / 6.0
        return 1.4826 * np.median(np.abs(e - np.median(e)))

    return float(2 * sigma(binned) / max(sigma(image), 1e-12))


# ---------------------------------------------------------------------------
# Correlated-noise bound -- REJECTED, NOT USED FOR ANY CLAIM.
# Failed validation: on synthetic ladder images (white Poisson noise, known
# truth) achieved error fell below this "bound" in 22-30% of images, because
# substrate texture in atom-free regions is counted as noise. An earlier
# variant using column-fit residuals failed the same way (model mismatch).
# Kept only so the negative result is reproducible.
#
# Real images are often filtered or scan-distorted, so
# pixel noise is spatially correlated and the white-noise bound above is too
# optimistic. Noise variance and correlation are measured in atom-free
# background (no atom model involved), scaled with intensity by the shot-noise
# model, and the Fisher information uses the full noise covariance.


def background_noise(image, xy, model, min_dist=8.0, max_lag=3, border=3):
    """Background noise variance, correlation rho[dy, dx], and intensity scale.

    Returns dict with sigma2_bg, rho, scale c such that var(mu) = c*(a*mu + b),
    and n_pixels used. Pixels farther than min_dist from every detection count
    as background; a broad Gaussian (sigma 4 px) removes slow background drift.
    """
    image = np.asarray(image, float)
    mask = np.ones(image.shape, bool)
    for x, y in np.asarray(xy, float).reshape(-1, 2):
        r = min(max(int(round(y)), 0), image.shape[0] - 1)
        c = min(max(int(round(x)), 0), image.shape[1] - 1)
        mask[r, c] = False
    mask = distance_transform_edt(mask) > min_dist
    mask[:border], mask[-border:], mask[:, :border], mask[:, -border:] = False, False, False, False
    n = int(mask.sum())
    if n < 300:
        return None
    hp = image - gaussian_filter(image, 4.0)
    sigma2 = float(hp[mask].var())
    H, W = image.shape
    L = 2 * max_lag + 1
    rho = np.zeros((L, L))
    hpc = hp - hp[mask].mean()
    for i, ly in enumerate(range(-max_lag, max_lag + 1)):
        for j, lx in enumerate(range(-max_lag, max_lag + 1)):
            r0, r1 = max(0, -ly), H - max(0, ly)
            c0, c1 = max(0, -lx), W - max(0, lx)
            m = mask[r0:r1, c0:c1] & mask[r0 + ly : r1 + ly, c0 + lx : c1 + lx]
            prod = hpc[r0:r1, c0:c1] * hpc[r0 + ly : r1 + ly, c0 + lx : c1 + lx]
            rho[i, j] = prod[m].mean() / sigma2 if m.any() else 0.0
    a, b = model
    bg_level = float(np.median(image[mask]))
    expected = a * bg_level + b
    scale = sigma2 / expected if expected > 1e-12 else np.nan
    return {"sigma2_bg": sigma2, "rho": rho, "scale": scale, "n_pixels": n, "bg_level": bg_level}


def _correlation_matrix(rho, k):
    m = rho.shape[0] // 2
    yy, xx = np.mgrid[0:k, 0:k]
    dy = yy.ravel()[:, None] - yy.ravel()[None, :]
    dx = xx.ravel()[:, None] - xx.ravel()[None, :]
    inside = (np.abs(dy) <= m) & (np.abs(dx) <= m)
    R = np.where(inside, rho[np.clip(dy + m, 0, 2 * m), np.clip(dx + m, 0, 2 * m)], 0.0)
    R = (R + R.T) / 2
    w, V = np.linalg.eigh(R)
    w = np.clip(w, 1e-3 * w.max(), None)  # keep it positive definite
    return (V * w) @ V.T


def column_crlb_correlated(image, xy, model, s):
    """CRLB with covariance Sigma = D^1/2 R D^1/2, D = c*(a*mu + b)."""
    image = np.asarray(image, float)
    xy = np.asarray(xy, float).reshape(-1, 2)
    noise = background_noise(image, xy, model)
    if noise is None or not np.isfinite(noise["scale"]):
        return None
    a, b = model
    c = noise["scale"]
    patches, DX, DY = _patches(image, xy)
    As, Bs, _ = _linear_fit(patches, DX, DY, s)
    Rinv = np.linalg.inv(_correlation_matrix(noise["rho"], patches.shape[1]))
    vx, vy = [], []
    for dx, dy, A, B in zip(DX, DY, As, Bs):
        A = max(A, 1e-12)
        r2 = dx**2 + dy**2
        g = np.exp(-r2 / (2 * s**2))
        var = np.maximum(c * (a * (B + A * g) + b), 1e-12).ravel()
        J = np.stack(
            [A * g * dx / s**2, A * g * dy / s**2, g, np.ones_like(g), A * g * r2 / s**3],
            axis=-1,
        ).reshape(-1, 5) / np.sqrt(var)[:, None]
        try:
            cov = np.linalg.inv(J.T @ Rinv @ J)
            vx.append(cov[0, 0]); vy.append(cov[1, 1])
        except np.linalg.LinAlgError:
            vx.append(np.inf); vy.append(np.inf)
    return {"var_x": np.array(vx), "var_y": np.array(vy), **noise}
