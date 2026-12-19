"""Joint Gaussian refinement of all columns, with per-column CRLB error bars.

Each column is modelled as A_i * exp(-r^2 / 2 s^2) on a local background B_i.
Neighbours overlap (spacing ~7-14 px vs PSF sigma ~2.2 px), so columns are
refined by block coordinate descent: for each column, the current model of all
other columns is subtracted from the data before a shot-noise-weighted
Gauss-Newton step on (x0, y0, A, B). This is a weighted least-squares
approximation to the Poisson maximum-likelihood estimate.

The error bar of each column is its CRLB (Fisher information at the fitted
parameters, same model and noise as the fit).
"""

import numpy as np

HALF = 4  # fit window half-width (px)


def _indices(xy, shape, half):
    rc = np.rint(np.asarray(xy, float)[:, ::-1]).astype(int)
    rc[:, 0] = np.clip(rc[:, 0], 0, shape[0] - 1)
    rc[:, 1] = np.clip(rc[:, 1], 0, shape[1] - 1)
    k = np.arange(-half, half + 1)
    rows = rc[:, 0, None, None] + k[None, :, None]
    cols = rc[:, 1, None, None] + k[None, None, :]
    rows = np.broadcast_to(rows, (len(rc), 2 * half + 1, 2 * half + 1))
    cols = np.broadcast_to(cols, (len(rc), 2 * half + 1, 2 * half + 1))
    return rows, cols


def _render(shape, rows, cols, comp):
    """Sum per-column patch contributions into a padded canvas."""
    half = (rows.shape[1] - 1) // 2
    canvas = np.zeros((shape[0] + 2 * half, shape[1] + 2 * half))
    np.add.at(canvas, (rows + half, cols + half), comp)
    return canvas


def refine(image, xy, s, noise_model, sweeps=5, half=HALF, wide=3, return_design=False):
    """Return refined xy (n,2), amplitudes, backgrounds, CRLB var_x, var_y.

    `wide` extra pixels are rendered around each column so that neighbour
    tails are subtracted beyond the fit window. With return_design=True a sixth
    item is returned: dict(J=(n,k,4) Jacobian, w=(n,k) weights, mu=(n,k) model)
    on the fit window at the final parameters, for sandwich covariances.
    """
    image = np.asarray(image, float)
    xy = np.asarray(xy, float).reshape(-1, 2).copy()
    n = len(xy)
    if n == 0:
        e = np.empty(0)
        return xy, e, e, e, e
    a, b = noise_model
    H = half + wide
    padded = np.pad(image, H, mode="reflect")
    A = np.full(n, np.nan)
    B = np.zeros(n)
    for sweep in range(sweeps + 1):
        rows, cols = _indices(xy, image.shape, H)
        dx = cols - xy[:, 0, None, None]
        dy = rows - xy[:, 1, None, None]
        g = np.exp(-(dx**2 + dy**2) / (2 * s**2))
        data = padded[rows + H, cols + H]
        if sweep == 0:
            inner = (slice(None), slice(wide, -wide), slice(wide, -wide))
            gi, di = g[inner], data[inner]
            m = gi[0].size
            Sg, Sgg = gi.sum((1, 2)), (gi * gi).sum((1, 2))
            Sp, Sgp = di.sum((1, 2)), (gi * di).sum((1, 2))
            det = m * Sgg - Sg**2
            A = np.maximum((m * Sgp - Sg * Sp) / det, 1e-9)
            B = (Sgg * Sp - Sg * Sgp) / det
        own = A[:, None, None] * g
        total = _render(image.shape, rows, cols, own)
        others = total[rows + H, cols + H] - own
        clean = data - others  # data with all other columns removed
        # fit window only
        sl = (slice(None), slice(wide, -wide), slice(wide, -wide))
        gw, dxw, dyw, cw = g[sl], dx[sl], dy[sl], clean[sl]
        mu = A[:, None, None] * gw + B[:, None, None]
        w = 1.0 / np.maximum(a * mu + b, 1e-12)
        J = np.stack(
            [A[:, None, None] * gw * dxw / s**2, A[:, None, None] * gw * dyw / s**2, gw, np.ones_like(gw)],
            axis=-1,
        ).reshape(n, -1, 4)
        wf = w.reshape(n, -1)
        r = (cw - mu).reshape(n, -1)
        Hm = np.einsum("nki,nk,nkj->nij", J, wf, J)
        if sweep == sweeps:
            break
        step = np.linalg.solve(Hm + 1e-9 * np.eye(4), np.einsum("nki,nk,nk->ni", J, wf, r)[..., None])[..., 0]
        step[:, :2] = np.clip(step[:, :2], -0.5, 0.5)
        # mu depends on x - x0, so d mu / d x0 = +A g dx / s^2 and x0 += step
        xy[:, 0] += step[:, 0]
        xy[:, 1] += step[:, 1]
        xy[:, 0] = np.clip(xy[:, 0], 0, image.shape[1] - 1)
        xy[:, 1] = np.clip(xy[:, 1], 0, image.shape[0] - 1)
        A = np.maximum(A + step[:, 2], 1e-9)
        B = B + step[:, 3]
    # CRLB at the fitted parameters (x0, y0, A, B; width treated as known)
    try:
        cov = np.linalg.inv(Hm)
        vx, vy = cov[:, 0, 0], cov[:, 1, 1]
    except np.linalg.LinAlgError:
        vx = vy = np.full(n, np.inf)
    if return_design:
        return xy, A, B, vx, vy, {"J": J, "w": wf, "mu": mu.reshape(n, -1)}
    return xy, A, B, vx, vy
