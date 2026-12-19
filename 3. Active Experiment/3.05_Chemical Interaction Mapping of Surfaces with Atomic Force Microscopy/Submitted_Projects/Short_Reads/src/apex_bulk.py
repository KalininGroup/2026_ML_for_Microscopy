"""P9: separate tip-apex and bulk-tip contributions, using the current prescan as apex marker.

Definitions (operational, stated up front):
  bulk  B(x,y,z) — laterally smooth part: macroscopic tip + substrate, modelled per height
                   as a plane c0(z) + c1(z)·x + c2(z)·y (allows sample tilt / slow lateral trend).
  apex  A = U − B — the laterally localised part produced by the last atoms of the tip
                   over the adsorbate. It must be short-ranged and co-located with the current.

The background plane is fitted only on "off-molecule" sites. Instead of fixed corners,
the sites are chosen from the tunnelling-current prescan: the current comes from the
apex alone and decays exponentially, so the lowest-current pixels are where the apex
sees only bare substrate. This is the usual on-site minus off-site subtraction, with the
off-site region picked by a physical signal rather than by position.

Statistical spread is estimated by repeating the fit over background quantiles and
plane/constant models (see ``ensemble``).
"""
import numpy as np


def background_mask(log_current, quantile=0.15):
    """Off-molecule sites: lowest-current fraction of the lateral grid."""
    return log_current <= np.quantile(log_current, quantile)


def design(y, x, order):
    """Polynomial lateral basis up to total degree ``order`` (0, 1 or 2), centred/scaled."""
    y = (y - 10.0) / 10.0
    x = (x - 10.0) / 10.0
    cols = [np.ones_like(y)]
    if order >= 1:
        cols += [y, x]
    if order >= 2:
        cols += [y * y, x * x, x * y]
    return np.column_stack(cols)


def choose_order(u, yy, xx, mask, orders=(1, 2), folds=5, seed=0):
    """Pick the lateral polynomial order by k-fold CV on the background sites."""
    idx = np.flatnonzero(mask.ravel())
    part = np.random.default_rng(seed).permutation(len(idx)) % folds
    v = u.reshape(-1, u.shape[-1])
    best = None
    for o in orders:
        a = design(yy.ravel()[idx], xx.ravel()[idx], o)
        err = 0.0
        for f in range(folds):
            tr, te = part != f, part == f
            coef = np.linalg.lstsq(a[tr], v[idx[tr]], rcond=None)[0]
            err += np.sum((a[te] @ coef - v[idx[te]]) ** 2)
        if best is None or err < best[0]:
            best = (err, o)
    return best[1]


def separate(u, yy, xx, mask, order=1, iters=5):
    """u (ny,nx,nz). Robust per-height plane fit on mask. Returns (apex, bulk)."""
    u = np.asarray(u, dtype=float)
    af = design(yy.ravel(), xx.ravel(), order)
    a = af[mask.ravel()]
    v = u[mask]                                   # (m, nz)
    w = np.ones(len(v))
    for _ in range(iters):                        # IRLS, Huber-like, shared weights over z
        coef = np.linalg.lstsq(a * w[:, None], v * w[:, None], rcond=None)[0]
        r = np.sqrt(np.mean((a @ coef - v) ** 2, axis=1))
        s = 1.5 * max(np.median(r), 1e-12)
        w = np.sqrt(np.minimum(1.0, s / np.maximum(r, 1e-12)))
    bulk = (af @ coef).reshape(u.shape)
    return u - bulk, bulk


def corner_mask(ny, nx, frac=0.075):
    m = np.zeros((ny, nx), bool)
    dy, dx = max(1, round(frac * ny)), max(1, round(frac * nx))
    for i in (slice(0, dy), slice(-dy, None)):
        for j in (slice(0, dx), slice(-dx, None)):
            m[i, j] = True
    return m


def ensemble(u, yy, xx, log_current, quantiles=(0.05, 0.1, 0.15, 0.2, 0.3)):
    """Apex/bulk mean and spread over background quantiles; order chosen by CV per quantile."""
    apexes = []
    for q in quantiles:
        m = background_mask(log_current, q)
        apexes.append(separate(u, yy, xx, m, choose_order(u, yy, xx, m))[0])
    apexes = np.stack(apexes)
    apex = apexes.mean(0)
    return apex, u - apex, apexes.std(0)


def decay_length(z, apex, zmin=0.0, zmax=4.0):
    """Exponential decay length of the apex lateral rms between zmin and zmax (Å)."""
    rms = np.sqrt(np.mean(apex ** 2, axis=(0, 1)))
    s = (z >= zmin) & (z <= zmax) & (rms > 0)
    slope = np.polyfit(z[s], np.log(rms[s]), 1)[0]
    return -1.0 / slope, rms


# ---------------------------------------------------------------- synthetic truth
def phthalocyanine_like(center, scale=1.0):
    """Atom positions (Å) for a 4-fold molecule: metal centre, inner ring, 4 arms."""
    pts = [(0.0, 0.0)]
    for k in range(8):
        t = np.pi * k / 4
        pts.append((2.0 * np.cos(t), 2.0 * np.sin(t)))
    for k in range(4):
        t = np.pi * k / 2 + np.pi / 4
        for r in (3.6, 4.8, 6.0):
            pts.append((r * np.cos(t), r * np.sin(t)))
    return np.array(pts) * scale + np.asarray(center)


def synthetic(case, n=48, size=19.9, z=None, seed=0):
    """Return (u, apex, bulk, log_current, yy, xx, z) in meV/Å with known split."""
    z = np.linspace(0, 30, 301) if z is None else z
    g = np.linspace(0, size, n)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    centre = {"centred": (10, 10), "corner": (4.5, 4.5), "edge": (10, 3.0)}[case.split("+")[0]]
    atoms = phthalocyanine_like(centre)
    d0 = 3.2                                       # apex–atom height at z = 0
    lateral = (yy[..., None] - atoms[:, 0]) ** 2 + (xx[..., None] - atoms[:, 1]) ** 2   # (n,n,atoms)
    r = np.sqrt(lateral[..., None] + (z + d0) ** 2)                                      # (n,n,atoms,nz)
    D, a, r0 = 25.0, 1.6, 3.4                      # Morse, meV / Å⁻¹ / Å
    apex = (D * ((1 - np.exp(-a * (r - r0))) ** 2 - 1)).sum(axis=2)
    apex -= apex[..., -1:]                         # zero at the far cut, like the SJ target
    current = 1e-3 + np.exp(-2.2 * (r[..., 0] - d0)).sum(axis=2)  # apex height z=0
    tilt = (8.0 * (xx - size / 2) - 4.0 * (yy - size / 2)) / size if "tilt" in case else 0 * xx
    if "curved" in case:                           # non-planar bulk: outside the plane model
        tilt = tilt + 4.0 * (((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size / 2) ** 2 - 0.66)
    long = -900.0 * np.exp(-z / 6.0) + 900.0 * np.exp(-30 / 6.0)
    bulk = long[None, None, :] * (1 + 0.02 * tilt[..., None])
    noise = np.random.default_rng(seed).normal(0, 1.0, apex.shape) if "noise" in case else 0.0
    u = apex + bulk + noise
    return u, apex, bulk, np.log(current), yy, xx, z
