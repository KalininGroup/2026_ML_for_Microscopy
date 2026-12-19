"""Adaptively fit overlapping bright columns from pixel data."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist


def _fit(im, p, px):
    h, w = im.shape
    n = len(p)
    q = p * px
    start = q.copy()
    index = _index(q, (np.array([w, h]) - 1) * px)
    if index is None:
        normal = np.array([0.0, 1.0])
        yr = np.array([0.0, h * px])
    else:
        normal = index[2]
        yr = np.sort(index[4])
    # Integrate five free normal scale factors between successive row
    # centers. At each pixel the displacement is relative to each spot.
    # This models different left/right widths caused by local resampling.
    basis = np.vstack(
        [
            np.zeros((1, 5)),
            (np.diff(yr)[:, None] * np.eye(5)[np.arange(len(yr) - 1) % 5]).cumsum(0),
        ]
    )
    strain = np.zeros(5)
    width = np.zeros(5)
    layer = np.argmin(abs((q @ normal)[:, None] - yr), axis=1) % 5
    # Coarse passes use a 2x stride, finishing at full resolution.
    sigma = 0.46
    tail = 0.0
    background = np.quantile(im, 0.12)
    ix, iy = np.rint(p).astype(int).T
    amp = (im[iy, ix] - background).clip(0.5, 8)
    # Fall back to the nested isotropic model for uniform peak profiles.
    simple = index is None
    for it in range(5):
        if it == 3 and abs(tail) < 0.035 and width.std() < 0.02 and strain.std() < 0.03:
            simple = True
            sigma *= np.exp(width.mean())
            tail = 0.0
            width.fill(0.0)
            strain.fill(0.0)
        if it in (0, 4):
            stride = 2 if it == 0 else 1
            r = int(np.ceil(2.6 / (px * stride)))
            dy, dx = np.mgrid[-r : r + 1, -r : r + 1]
            disk = dx**2 + dy**2 <= r**2
            x, y = (
                np.rint(p / stride).astype(int)[:, :, None]
                + np.stack([dx[disk], dy[disk]])
            ).transpose(1, 0, 2)
            data = im[::stride, ::stride]
            ny, nx = data.shape
            mask = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
            ids = np.nonzero(mask)[0]
            x, y = x[mask], y[mask]
            pixel = y * nx + x
            x, y = x * px * stride, y * px * stride
            ptr = np.r_[0, np.tile(np.bincount(ids, minlength=n), 3)].cumsum()
            idx = np.tile(pixel, 3)
            # Suppress the influence of unobserved neighbors beyond the field.
            yy, xx = np.indices(data.shape)
            edge = np.minimum(np.minimum(xx, nx - 1 - xx), np.minimum(yy, ny - 1 - yy))
            weight = (edge.ravel() * px * stride / 1.5).clip(0.05, 1) ** 4
            height = (xx * normal[0] + yy * normal[1]).ravel() * px * stride
            fields = np.array([np.interp(height, yr, a) for a in basis.T]).T
        local = sigma * np.exp(width[layer[ids]])
        X, Y = (x - q[ids, 0]) / local, (y - q[ids, 1]) / local
        center = np.array([np.interp(q @ normal, yr, a) for a in basis.T]).T
        adjust = ((fields @ strain)[pixel] - (center @ strain)[ids]) / local
        X, Y = X + normal[0] * adjust, Y + normal[1] * adjust
        d2 = X**2 + Y**2
        g = np.exp(-0.5 * d2)
        broad = np.exp(-0.5 * d2 / 4.0)
        strength = amp[ids]
        value = (g + tail * broad) * strength
        slope = (g + tail * broad / 4.0) * strength
        # Sparse per-column Jacobian for amplitude and x,y displacements.
        # Dense shared columns for offset, overall width, broad tail, five
        # interval strains and five site widths. Damped Gauss-Newton updates.
        J = csr_matrix(
            (np.array([g + tail * broad, slope * X, slope * Y]).ravel(), idx, ptr),
            shape=(3 * n, data.size),
        )
        B = np.stack(
            [
                np.ones(data.size),
                np.bincount(pixel, slope * d2, minlength=data.size),
                np.bincount(pixel, broad * strength, minlength=data.size),
            ],
            1,
        )
        gradient = slope * (X * normal[0] + Y * normal[1]) / local
        change = np.array(
            [
                np.bincount(pixel, gradient * (c[ids] - f[pixel]), minlength=data.size)
                for c, f in zip(center.T, fields.T)
            ]
        ).T
        site = np.array(
            [
                np.bincount(pixel, slope * d2 * (layer[ids] == j), minlength=data.size)
                for j in range(5)
            ]
        ).T
        B = np.column_stack([B, change, site])
        if simple:
            B[:, 2:] = 0.0
        resid = (
            data.ravel() - background - np.bincount(pixel, value, minlength=data.size)
        )
        JW = J.copy()
        JW.data *= weight[idx]
        H = np.empty((3 * n + 13, 3 * n + 13))
        H[:-13, :-13] = (JW @ J.T).toarray()
        H[:-13, -13:] = JW @ B
        H[-13:, :-13] = H[:-13, -13:].T
        H[-13:, -13:] = B.T @ (weight[:, None] * B)
        H.flat[:: len(H) + 1] += 0.15
        rhs = np.r_[JW @ resid, B.T @ (weight * resid)]
        step = np.linalg.solve(H, rhs)
        da, dx, dy = step[:-13].reshape(3, n)
        q = np.clip(
            q + np.stack([dx, dy], 1).clip(-0.25, 0.25) * sigma,
            start - 0.23,
            start + 0.23,
        )
        amp = (amp + da).clip(0.1, 10)
        background += step[-13]
        width = np.clip(width + step[-5:], -0.2, 0.2)
        strain = np.clip(strain + step[-10:-5], -0.18, 0.18)
        tail = np.clip(tail + step[-11], -0.2, 0.6)
        sigma = np.clip(sigma * (1 + step[-12].clip(-0.25, 0.25)), 0.16, 0.75)
    return q


def _index(q, extent):
    """Fit repeated layers with independent offsets, no inversion constraints."""
    depth = np.minimum(q, extent - q).min(1)
    keep = depth > 0.7
    p = q[keep]
    if len(p) < 35:
        return None
    a, b = np.triu_indices(len(p), 1)
    v = p[a] - p[b]
    v = v[abs(np.linalg.norm(v, axis=1) - 3.45) < 0.42]
    if len(v) < 10:
        return None
    v = np.vstack((v, -v))
    t = v[np.argmax((cdist(v, v) < 0.2).sum(1))]
    t = np.median(v[np.linalg.norm(v - t, axis=1) < 0.25], axis=0)
    pitch = np.linalg.norm(t)
    u = t / pitch
    for _ in range(2):
        normal = np.array([-u[1], u[0]])
        y = p @ normal
        order = np.argsort(y)
        rows = np.split(order, np.where(np.diff(y[order]) > 0.6)[0] + 1)
        if not 8 <= len(rows) <= 24:
            return None
        centered = np.vstack([p[r] - p[r].mean(0) for r in rows])
        u = np.linalg.svd(centered, full_matrices=False)[2][0]
    normal = np.array([-u[1], u[0]])
    yr = np.array([np.median(p[r] @ normal) for r in rows])
    row = np.argmin(abs((q @ normal)[:, None] - yr), axis=1)
    x = q @ u / pitch
    xr = np.array(
        [np.angle(np.exp(2j * np.pi * x[keep][r]).mean()) / (2 * np.pi) for r in rows]
    )
    col = np.round(x - xr[row])
    # Infer a five-layer repeat only when gaps occur every fifth row.
    gap = np.flatnonzero(abs(np.diff(yr)) > 2.25)
    if len(gap) < 2 or not (np.diff(gap) == 5).all():
        return None
    b, layer = np.divmod(row - gap[0] - 1, 5)
    X = np.column_stack([col, np.eye(len(rows))[row]])
    Y = np.column_stack([b, np.eye(5)[layer]])
    return depth, keep, normal, u, yr, X, Y


def _rows(q, extent):
    index = _index(q, extent)
    if index is None:
        return q
    depth, keep, normal, u, _yr, X, Y = index
    W0 = keep * (depth / 1.8).clip(0.1, 1) ** 4
    W = W0.copy()
    for _ in range(3):
        z = W[:, None] ** 0.5
        a = X @ np.linalg.lstsq(X * z, (q @ u) * z[:, 0], rcond=None)[0]
        c = Y @ np.linalg.lstsq(Y * z, (q @ normal) * z[:, 0], rcond=None)[0]
        fit = a[:, None] * u + c[:, None] * normal
        err = np.linalg.norm(q - fit, axis=1)
        W = W0 * np.minimum(1, 0.07 / np.maximum(err, 1e-6))
    if np.median(err[keep]) > 0.08:
        return q
    return np.where(((err < 0.16) & keep)[:, None], fit, q)


def refine(image, points_xy, pixel_A, *, project=True):
    """Return one x,y pair per input point. Disable project to skip final row pooling."""
    im = np.asarray(image, dtype=float)
    p = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    if (
        im.ndim != 2
        or not np.isfinite(im).all()
        or not (np.isfinite(pixel_A) and pixel_A > 0)
        or not np.isfinite(p).all()
    ):
        raise ValueError(
            "Expected finite 2D image, finite coordinates and positive pixel size"
        )
    keep = ((p >= 0) & (p <= np.array(im.shape[::-1]) - 1)).all(1)
    if keep.sum() > 512 or pixel_A < 0.04:
        raise ValueError(
            "Designed for small fields with at most 512 columns and pixel size >=0.04 A"
        )
    if keep.sum() < 2 or im.std() < 1e-8:
        return p.copy()
    q = _fit((im - im.mean()) / im.std(), p[keep], pixel_A)
    out = p.copy()
    if project:
        q = _rows(q, (np.array(im.shape[::-1]) - 1) * pixel_A)
    out[keep] = q / pixel_A
    return out
