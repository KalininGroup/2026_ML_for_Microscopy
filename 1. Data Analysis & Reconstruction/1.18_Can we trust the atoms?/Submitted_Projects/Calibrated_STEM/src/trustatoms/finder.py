"""A physics-motivated, label-free atomic-column finder.

Design (every choice is made without labels, per image):

1. Robust normalisation (1st/99th percentile), as in the starter, so raw and enhanced
   images enter the finder on the same footing.
2. Local noise map. Synthetic and experimental STEM noise is signal dependent (shot noise),
   so a single global noise level over-thresholds dark regions and under-thresholds bright
   ones. We estimate a smooth local standard deviation from a high-pass residual.
3. Lattice spacing ``a`` from the first ring of the image autocorrelation. Non-maximum
   suppression uses a *disk* of radius ``rho * a`` instead of the starter's fixed 9x9 square,
   which suppresses weak columns diagonally adjacent to brighter ones.
4. Matched filter: a Gaussian of width ``sigma`` (the PSF width of a column). For a known
   peak shape in white noise this is the optimal linear detector.
5. CFAR-style acceptance: a candidate's prominence above its local background, divided by
   the local noise *after* filtering, must exceed ``z_min`` (a false-alarm control in noise
   units) and its normalised height must exceed ``rel_min``.
6. Sub-pixel refinement on a lightly smoothed image by iterated Gaussian-weighted centroid
   with local background removal, which is far less biased by neighbours than a flat 5x5
   centroid.

The same finder (same parameters) is applied to raw and enhanced images, so differences in
its output can be attributed to the enhancement.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter, map_coordinates

_WHITE = {}


def _white_noise_factor(kind, sigma):
    """Std of a filtered unit-variance white-noise field (numerical, cached)."""
    key = (kind, round(float(sigma), 3))
    if key not in _WHITE:
        rng = np.random.default_rng(0)
        n = rng.standard_normal((256, 256))
        if kind == "smooth":
            f = gaussian_filter(n, sigma) if sigma > 0 else n
        else:  # high-pass residual used by the noise estimator
            f = n - gaussian_filter(n, sigma)
        _WHITE[key] = float(f[16:-16, 16:-16].std())
    return _WHITE[key]


def normalise(image):
    image = np.asarray(image, dtype=float)
    lo, hi = np.percentile(image, [1, 99])
    return (image - lo) / max(hi - lo, 1e-12)


def noise_map(scaled, window=6.0):
    """Smooth local noise std of a (normalised) image from a high-pass residual."""
    residual = scaled - gaussian_filter(scaled, 1.0)
    # Robust global level guards against regions with no signal and no noise.
    mad = np.median(np.abs(residual - np.median(residual))) / 0.6745
    local = np.sqrt(gaussian_filter(residual**2, window))
    factor = _white_noise_factor("highpass", 1.0)
    return np.maximum(np.maximum(local, 0.5 * mad), 1e-6) / factor, mad / factor


def estimate_spacing(scaled, lo=4.0, hi=40.0, default=10.0):
    """Nearest-neighbour lattice spacing from the first autocorrelation ring (pixels)."""
    img = gaussian_filter(scaled, 1.0)
    img = img - img.mean()
    f = np.fft.fft2(img, s=(2 * img.shape[0], 2 * img.shape[1]))
    ac = np.fft.fftshift(np.fft.ifft2(np.abs(f) ** 2).real)
    cy, cx = np.array(ac.shape) // 2
    yy, xx = np.indices(ac.shape)
    r = np.hypot(yy - cy, xx - cx)
    rb = np.round(r).astype(int)
    nbin = int(hi) + 2
    prof = np.bincount(rb.ravel(), ac.ravel(), minlength=nbin)[:nbin]
    cnt = np.bincount(rb.ravel(), minlength=nbin)[:nbin]
    prof = prof / np.maximum(cnt, 1)
    # The particle envelope adds a slowly decaying trend: remove it with a linear-in-r
    # baseline fitted over [lo, hi] before looking for the first ring maximum.
    rr = np.arange(nbin)
    sel = (rr >= lo) & (rr <= hi)
    if prof[0] <= 0 or sel.sum() < 5:
        return default
    p = prof[sel]
    trend = np.polyval(np.polyfit(rr[sel], p, 2), rr[sel])
    d = p - trend
    for i in range(1, len(d) - 1):
        if d[i] > d[i - 1] and d[i] >= d[i + 1] and d[i] > 0:
            # parabolic sub-bin refinement
            den = d[i - 1] - 2 * d[i] + d[i + 1]
            off = 0.5 * (d[i - 1] - d[i + 1]) / den if den != 0 else 0.0
            return float(np.clip(rr[sel][i] + off, lo, hi))
    return default


def estimate_spacing_peaks(smooth, z, z_strong=8.0, nms=3.0, default=None):
    """Median nearest-neighbour distance between strong, well-separated maxima (pixels).

    Robust for rhombic/rectangular lattices where the autocorrelation's first ring can
    lock onto the second-neighbour shell. Returns ``default`` with < 6 strong peaks.
    """
    from scipy.spatial import cKDTree

    is_max = smooth == maximum_filter(smooth, footprint=_disk(nms), mode="nearest")
    rows, cols = np.nonzero(is_max & (z > z_strong))
    if len(rows) < 6:
        return default
    pts = np.column_stack([rows, cols]).astype(float)
    d = cKDTree(pts).query(pts, 2)[0][:, 1]
    return float(np.median(d))


def _disk(radius):
    r = max(1, int(np.floor(radius)))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return (xx**2 + yy**2) <= radius**2 + 1e-9


@dataclass
class FinderParams:
    sigma: float = 1.5  # matched-filter width (px); 0 = no filtering
    rho: float = 0.4  # NMS radius as a fraction of lattice spacing
    z_min: float = 4.0  # CFAR threshold on prominence / filtered local noise
    rel_min: float = 0.08  # minimum normalised filtered height
    bg_scale: float = 0.8  # background disk radius as a fraction of spacing
    refine_sigma: float = 1.0  # smoothing before sub-pixel refinement (px)
    refine_iters: int = 3
    spacing: float = 0.0  # >0 fixes the spacing (px); 0 = estimate per image
    min_nms: float = 3.0  # lower bound on the NMS radius (px)

    def to_dict(self):
        return asdict(self)


def refine_positions(image, rc, radius, iters=3):
    """Iterated Gaussian-weighted centroid with local background removal."""
    if len(rc) == 0:
        return np.empty((0, 2))
    h, w = image.shape
    r = int(np.ceil(radius))
    oy, ox = np.mgrid[-r : r + 1, -r : r + 1]
    pos = rc.astype(float).copy()  # (row, col)
    s2 = (0.6 * radius) ** 2
    for _ in range(iters):
        cy = np.round(pos[:, 0]).astype(int)
        cx = np.round(pos[:, 1]).astype(int)
        yy = np.clip(cy[:, None, None] + oy[None], 0, h - 1)
        xx = np.clip(cx[:, None, None] + ox[None], 0, w - 1)
        patch = image[yy, xx]
        bg = patch.reshape(len(pos), -1).min(axis=1)[:, None, None]
        dy = yy - pos[:, 0, None, None]
        dx = xx - pos[:, 1, None, None]
        wgt = np.maximum(patch - bg, 0) * np.exp(-(dx**2 + dy**2) / (2 * s2))
        tot = wgt.sum(axis=(1, 2))
        ok = tot > 0
        ny = (wgt * yy).sum(axis=(1, 2)) / np.where(ok, tot, 1)
        nx = (wgt * xx).sum(axis=(1, 2)) / np.where(ok, tot, 1)
        new = np.column_stack([ny, nx])
        # never move more than half a spacing from the integer peak
        step = new - rc
        too_far = np.hypot(step[:, 0], step[:, 1]) > radius
        new[too_far | ~ok] = pos[too_far | ~ok]
        pos = new
    pos[:, 0] = np.clip(pos[:, 0], 0, h - 1e-3)
    pos[:, 1] = np.clip(pos[:, 1], 0, w - 1e-3)
    return pos


def find_columns(image, params=None, spacing=None, return_maps=False):
    """Locate atomic columns. Returns dict with xy (x=col, y=row), per-column z-scores."""
    p = params or FinderParams()
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite 2D image")
    scaled = normalise(image)
    noise, noise_global = noise_map(scaled)
    smooth = gaussian_filter(scaled, p.sigma) if p.sigma > 0 else scaled
    filt_noise = noise * _white_noise_factor("smooth", p.sigma)
    if spacing is None and p.spacing > 0:
        spacing = p.spacing
    if spacing is None:
        # pass 1: provisional background on a small scale -> strong peaks -> NN spacing
        bg0 = minimum_filter(smooth, footprint=_disk(5.0), mode="nearest")
        spacing = estimate_spacing_peaks(smooth, (smooth - bg0) / filt_noise)
        if spacing is None:
            spacing = estimate_spacing(scaled)
    nms_r = max(p.min_nms, p.rho * spacing)
    is_max = smooth == maximum_filter(smooth, footprint=_disk(nms_r), mode="nearest")
    bg = minimum_filter(smooth, footprint=_disk(max(2.0, p.bg_scale * spacing)), mode="nearest")
    prominence = smooth - bg
    z = prominence / filt_noise
    keep = is_max & (z > p.z_min) & (smooth > p.rel_min) & (prominence > 1e-8)
    rows, cols = np.nonzero(keep)
    order = np.lexsort((cols, rows, -smooth[rows, cols]))
    rows, cols = rows[order], cols[order]
    # explicit NMS (plateaus / ties)
    kept = []
    taken = np.zeros(len(rows), bool)
    if len(rows):
        rc = np.column_stack([rows, cols]).astype(float)
        for i in range(len(rows)):
            if taken[i]:
                continue
            kept.append(i)
            d2 = ((rc[i + 1 :] - rc[i]) ** 2).sum(1)
            taken[i + 1 :] |= d2 < nms_r**2
    rows, cols = rows[kept], cols[kept]
    ref_img = gaussian_filter(scaled, p.refine_sigma) if p.refine_sigma > 0 else scaled
    rc = refine_positions(
        ref_img, np.column_stack([rows, cols]), max(1.5, min(0.5 * spacing, 4.0)), p.refine_iters
    )
    out = {
        "xy": rc[:, ::-1].copy() if len(rc) else np.empty((0, 2)),
        "z": z[rows, cols] if len(rows) else np.empty(0),
        "height": smooth[rows, cols] if len(rows) else np.empty(0),
        "spacing": float(spacing),
        "noise_global": float(noise_global),
    }
    if return_maps:
        out.update(scaled=scaled, smooth=smooth, noise=noise, z_map=z, bg=bg)
    return out


def sample(img, xy):
    """Bilinear sample at (x, y) points."""
    if len(xy) == 0:
        return np.empty(0)
    return map_coordinates(img, [xy[:, 1], xy[:, 0]], order=1, mode="nearest")
