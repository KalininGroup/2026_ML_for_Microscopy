"""Atom-position refinement and localisation-error estimation.

The provided coordinates are centroids of segmented pixel blobs. Here each atom is
re-fitted on the raw HAADF image with a 2D Gaussian plus constant background, all atoms of
a frame at once (batched Levenberg-Marquardt). The precision of the fit is estimated by
parametric bootstrap: synthetic patches are drawn from the fitted model plus noise of the
measured residual level, and re-fitted.
"""
import numpy as np

R_WIN = 4          # half-width of the fitting window, px (nearest neighbour is ~9 px)
_yy, _xx = np.mgrid[-R_WIN:R_WIN + 1, -R_WIN:R_WIN + 1]
_MASK = (_yy ** 2 + _xx ** 2) <= R_WIN ** 2 + 0.5
_DY, _DX = _yy[_MASK].astype(float), _xx[_MASK].astype(float)


def extract_patches(img, rc):
    """Masked pixel values around the rounded atom positions. Returns (patches, origin, valid)."""
    h, w = img.shape
    org = np.round(rc).astype(int)
    valid = (org[:, 0] >= R_WIN) & (org[:, 0] < h - R_WIN) & (org[:, 1] >= R_WIN) & (org[:, 1] < w - R_WIN)
    o = np.clip(org, R_WIN, [h - R_WIN - 1, w - R_WIN - 1])
    patches = img[o[:, 0, None] + _DY.astype(int), o[:, 1, None] + _DX.astype(int)]
    return patches.astype(float), o, valid


def _model(p):
    """p: (n, 5) = [y0, x0, amplitude, sigma, background] relative to the patch origin."""
    y0, x0, a, s, b = p.T
    dy = _DY[None] - y0[:, None]
    dx = _DX[None] - x0[:, None]
    g = np.exp(-(dy ** 2 + dx ** 2) / (2 * s[:, None] ** 2))
    f = b[:, None] + a[:, None] * g
    # Jacobian, shape (n, npix, 5)
    J = np.empty(f.shape + (5,))
    J[..., 0] = a[:, None] * g * dy / s[:, None] ** 2
    J[..., 1] = a[:, None] * g * dx / s[:, None] ** 2
    J[..., 2] = g
    J[..., 3] = a[:, None] * g * (dy ** 2 + dx ** 2) / s[:, None] ** 3
    J[..., 4] = 1.0
    return f, J


def fit_gaussians(patches, p0=None, sigma=None, n_iter=30):
    """Batched Levenberg-Marquardt fit of one Gaussian + background per patch.

    If sigma is given (px, scalar or per patch) the Gaussian width is held fixed. At the
    signal-to-noise of single C atoms here, a free width collapses onto noise pixels.
    """
    n = len(patches)
    if p0 is None:
        b0 = np.percentile(patches, 20, axis=1)
        a0 = np.clip(patches.mean(1) - b0, 1e-3, None) * 3
        s0 = np.full(n, 2.0) if sigma is None else np.broadcast_to(sigma, (n,)).astype(float)
        p0 = np.column_stack([np.zeros(n), np.zeros(n), a0, s0, b0])
    p = p0.copy()
    lam = np.full(n, 1e-2)
    fixed = sigma is not None
    if fixed:
        p[:, 3] = np.broadcast_to(sigma, (n,))
    f, J = _model(p)
    if fixed:
        J[..., 3] = 0.0
    cost = ((patches - f) ** 2).sum(1)
    for _ in range(n_iter):
        r = patches - f
        JtJ = np.einsum("npi,npj->nij", J, J)
        Jtr = np.einsum("npi,np->ni", J, r)
        A = JtJ + lam[:, None, None] * np.eye(5)[None] * np.diagonal(JtJ, axis1=1, axis2=2)[:, :, None]
        step = np.linalg.solve(A + 1e-9 * np.eye(5)[None], Jtr[..., None])[..., 0]
        step[:, :2] = np.clip(step[:, :2], -1, 1)
        p_new = p + step
        p_new[:, 3] = np.clip(np.abs(p_new[:, 3]), 0.5, 6.0)
        f_new, J_new = _model(p_new)
        if fixed:
            J_new[..., 3] = 0.0
        cost_new = ((patches - f_new) ** 2).sum(1)
        better = cost_new < cost
        p[better], f[better], J[better], cost[better] = p_new[better], f_new[better], J_new[better], cost_new[better]
        lam = np.where(better, lam * 0.3, lam * 10)
    resid = np.sqrt(cost / (patches.shape[1] - 5))
    ok = (np.abs(p[:, 0]) < 2.5) & (np.abs(p[:, 1]) < 2.5) & (p[:, 2] > 0)
    return p, resid, ok


def refine_frame(img, rc, sigma):
    """Return refined [row, col], fit parameters, residual noise and success flags.

    sigma: fixed Gaussian width in px, scalar or one value per atom.
    """
    patches, org, valid = extract_patches(img, rc)
    p, resid, ok = fit_gaussians(patches, sigma=sigma)
    rc_fit = org + p[:, :2]
    ok &= valid
    rc_fit[~ok] = rc[~ok]
    return rc_fit, p, resid, ok


def bootstrap_precision(p, resid, n_rep=20, rng=None):
    """Per-atom localisation s.d. (px, per axis) by re-fitting synthetic noisy patches."""
    rng = rng or np.random.default_rng(1)
    clean, _ = _model(p)
    shifts = []
    for _ in range(n_rep):
        noisy = clean + rng.normal(size=clean.shape) * resid[:, None]
        q, _, _ = fit_gaussians(noisy, p0=p.copy(), sigma=p[:, 3])
        shifts.append(q[:, :2] - p[:, :2])
    shifts = np.array(shifts)            # (rep, n, 2)
    return shifts.std(axis=0).mean(axis=1)
