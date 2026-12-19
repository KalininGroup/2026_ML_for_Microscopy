"""Fixed atom finder, enhancement zoo and per-column trust signals.

Design rule: every enhancer feeds the SAME detector with the SAME parameters
(the starter's local-maxima + centroid readout), so any change in the result
is attributable to the enhancement alone.
"""

import numpy as np
from scipy.ndimage import (
    find_objects,
    gaussian_filter,
    label,
    maximum_filter,
    median_filter,
    minimum_filter,
)
from scipy.spatial import cKDTree

MIN_DISTANCE = 4
THRESHOLD = 0.25


# ---------------------------------------------------------------- scaling/noise
def scale(image):
    """Starter normalisation: 1st/99th percentile -> 0/1 (on the RAW image)."""
    image = np.asarray(image, float)
    lo, hi = np.percentile(image, [1, 99])
    return (image - lo) / max(hi - lo, 1e-12)


def noise_sigma(scaled):
    """Starter robust noise estimate (MAD of the residual after sigma=1 blur)."""
    residual = scaled - gaussian_filter(scaled, 1)
    return float(np.median(np.abs(residual - np.median(residual))) / 0.6745)


def white_noise_sigma(scaled):
    """Robust white-noise sigma from the finest diagonal wavelet band."""
    from skimage.restoration import estimate_sigma

    return float(estimate_sigma(scaled))


# ---------------------------------------------------------------- enhancers
def _nlm(x, s):
    from skimage.restoration import denoise_nl_means

    return denoise_nl_means(
        x, h=0.8 * s, sigma=s, patch_size=5, patch_distance=6, fast_mode=True
    )


def _tv(x, s):
    from skimage.restoration import denoise_tv_chambolle

    return denoise_tv_chambolle(x, weight=1.5 * s)


def _wavelet(x, s):
    from skimage.restoration import denoise_wavelet

    return denoise_wavelet(x, sigma=s, mode="soft", method="BayesShrink", rescale_sigma=True)


def _bm3d(x, s):
    import bm3d

    return np.asarray(bm3d.bm3d(x, sigma_psd=max(s, 1e-4)), float)


def _bilateral(x, s):
    from skimage.restoration import denoise_bilateral

    off = x.min()
    span = max(x.max() - off, 1e-12)
    y = denoise_bilateral((x - off) / span, sigma_color=2 * s / span, sigma_spatial=1.5)
    return y * span + off


ENHANCERS = {
    "raw": lambda x, s: x.copy(),
    "gauss0.5": lambda x, s: gaussian_filter(x, 0.5),
    "gauss1": lambda x, s: gaussian_filter(x, 1.0),  # = starter "gaussian"
    "gauss2": lambda x, s: gaussian_filter(x, 2.0),
    "median3": lambda x, s: median_filter(x, size=3),
    "nlm": _nlm,
    "tv": _tv,
    "wavelet": _wavelet,
    "bilateral": _bilateral,
    "bm3d": _bm3d,
}
FAST = ["raw", "gauss0.5", "gauss1", "gauss2", "median3", "tv", "wavelet"]


def enhance(name, scaled, sigma=None):
    s = white_noise_sigma(scaled) if sigma is None else sigma
    return np.asarray(ENHANCERS[name](scaled, s), float)


# ---------------------------------------------------------------- fixed detector
def detect(processed, min_distance=MIN_DISTANCE, threshold=THRESHOLD):
    """The starter's readout (local maxima > threshold, NMS, 5x5 centroid).

    `processed` must already be on the raw-scaled intensity axis.
    Returns xy (N,2) in (col,row) pixels, integer peak rows/cols and prominence.
    """
    size = 2 * min_distance + 1
    floor = minimum_filter(processed, size=size, mode="reflect")
    mask = (
        (processed == maximum_filter(processed, size=size, mode="reflect"))
        & (processed > threshold)
        & (processed - floor > 1e-8)
    )
    labels, count = label(mask)
    candidates = []
    # Same result as the starter's per-label np.where scan (first row-major
    # maximum of each plateau), restricted to each label's bounding box.
    for k, sl in enumerate(find_objects(labels), start=1):
        sub = labels[sl] == k
        rows, cols = np.nonzero(sub)
        vals = processed[sl][rows, cols]
        j = int(np.argmax(vals))
        r, c = rows[j] + sl[0].start, cols[j] + sl[1].start
        candidates.append((processed[r, c], int(r), int(c)))
    # Greedy NMS identical to the starter's, but neighbours are looked up in a
    # grid of cell size min_distance (the starter's all-pairs loop is O(n^2),
    # which is prohibitive for 1024^2 images with ~10^4 candidates).
    kept, grid, md2 = [], {}, min_distance**2
    for _, row, col in sorted(candidates, key=lambda x: (-x[0], x[1], x[2])):
        gr, gc = row // min_distance, col // min_distance
        ok = True
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                for r, c in grid.get((gr + dr, gc + dc), ()):
                    if (row - r) ** 2 + (col - c) ** 2 < md2:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            kept.append((row, col))
            grid.setdefault((gr, gc), []).append((row, col))
    pts, prom = [], []
    for row, col in kept:
        r0, r1 = max(0, row - 2), min(processed.shape[0], row + 3)
        c0, c1 = max(0, col - 2), min(processed.shape[1], col + 3)
        patch = processed[r0:r1, c0:c1]
        w = np.maximum(patch - patch.min(), 0)
        tot = w.sum()
        yy, xx = np.mgrid[r0:r1, c0:c1]
        pts.append(
            [float((w * xx).sum() / tot), float((w * yy).sum() / tot)] if tot else [col, row]
        )
        prom.append(max(float(processed[row, col] - floor[row, col]), 0.0))
    return np.asarray(pts, float).reshape(-1, 2), np.asarray(prom, float)


def starter_confidence(prom, noise):
    c = prom / (prom + 3 * noise + 1e-12)
    return c, (float(np.median(c)) if len(c) else 0.0)


# ---------------------------------------------------------------- trust signals
def raw_evidence(scaled, xy, noise, psf_sigma=1.5, r_in=3, r_out=5):
    """Matched-filter z-score of a Gaussian peak at each position, measured in
    the RAW image: z = (template-weighted mean inside - annulus median) / se.

    Enhancement cannot create information, so a column the raw data do not
    support (low z) is a candidate hallucination whatever the enhanced image shows.
    """
    h, w = scaled.shape
    out = np.zeros(len(xy))
    R = r_out + 1
    for i, (x, y) in enumerate(xy):
        cx, cy = int(round(x)), int(round(y))
        r0, r1, c0, c1 = max(0, cy - R), min(h, cy + R + 1), max(0, cx - R), min(w, cx + R + 1)
        yy, xx = np.mgrid[r0:r1, c0:c1]
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        patch = scaled[r0:r1, c0:c1]
        g = np.exp(-d2 / (2 * psf_sigma**2))
        inner = d2 <= r_in**2
        ring = (d2 > r_in**2) & (d2 <= r_out**2)
        if inner.sum() < 3 or ring.sum() < 5:
            continue
        wts = g[inner] / g[inner].sum()
        signal = float((wts * patch[inner]).sum())
        bg = float(np.median(patch[ring]))
        se = noise * np.sqrt((wts**2).sum() + np.pi / 2 / ring.sum())
        out[i] = (signal - bg) / max(se, 1e-12)
    return out


def match_to(a, b, tol=2.0):
    """For each point in a: distance to nearest point in b (inf if none)."""
    if len(a) == 0:
        return np.zeros(0)
    if len(b) == 0:
        return np.full(len(a), np.inf)
    d, _ = cKDTree(b).query(a)
    return d


def bootstrap(scaled, enhancer, xy, sigma, k=12, seed=0, tol=2.0):
    """Parametric bootstrap of the whole enhance->detect pipeline.

    The enhanced image is the 'clean' estimate; k replicates add white noise of
    the estimated sigma and re-run the pipeline. Returns per-column persistence
    (fraction of replicates with a detection within tol) and positional scatter,
    plus the replicate detection counts (to estimate count instability).
    """
    rng = np.random.default_rng(seed)
    clean = enhance(enhancer, scaled, sigma)
    hits = np.zeros(len(xy))
    disp = [[] for _ in range(len(xy))]
    counts = []
    for _ in range(k):
        noisy = clean + rng.normal(0, sigma, clean.shape)
        rxy, _ = detect(enhance(enhancer, noisy, sigma))
        counts.append(len(rxy))
        if len(rxy) and len(xy):
            d, j = cKDTree(rxy).query(xy)
            for i in np.where(d <= tol)[0]:
                hits[i] += 1
                disp[i].append(rxy[j[i]] - xy[i])
    scatter = np.array(
        [np.sqrt(np.mean(np.sum(np.square(v), 1))) if len(v) else tol for v in disp]
    )
    return hits / k, scatter, np.asarray(counts)


def geometry(xy, shape):
    """Nearest-neighbour distance (relative to image median) and border distance."""
    h, w = shape
    n = len(xy)
    if n < 2:
        return np.ones(n), np.full(n, 99.0)
    d, _ = cKDTree(xy).query(xy, 2)
    nn = d[:, 1] / max(np.median(d[:, 1]), 1e-9)
    border = np.minimum.reduce([xy[:, 0], xy[:, 1], w - 1 - xy[:, 0], h - 1 - xy[:, 1]])
    return nn, border


def column_features(scaled, enhancer, xy, prom, noise, sigma_w, raw_xy, boot=True, k=12):
    rawz = raw_evidence(scaled, xy, noise)
    d_raw = match_to(xy, raw_xy)
    nn, border = geometry(xy, scaled.shape)
    feats = {
        "prom_snr": prom / max(noise, 1e-12),
        "raw_z": rawz,
        "in_raw": (d_raw <= 2.0).astype(float),
        "shift_vs_raw": np.where(np.isfinite(d_raw), np.minimum(d_raw, 2.0), 2.0),
        "nn_rel": nn,
        "border": np.minimum(border, 10.0),
    }
    if boot:
        pers, scat, counts = bootstrap(scaled, enhancer, xy, sigma_w, k=k)
        feats["persistence"] = pers
        feats["boot_scatter"] = scat
    else:
        counts = None
    return feats, counts


def estimate_spacing(scaled, rmax=80):
    """Reference-free lattice-scale estimate (px) from the image autocorrelation:
    distance of the first local maximum of the radially averaged autocorrelation
    after its first minimum. Returns (spacing, prominence); prominence (peak minus
    preceding minimum, autocorrelation normalised to 1 at zero lag) is low when
    the lattice is weak or absent and the estimate is unreliable."""
    x = scaled - scaled.mean()
    h, w = x.shape
    f = np.fft.rfft2(x, s=(2 * h, 2 * w))
    ac = np.fft.irfft2(np.abs(f) ** 2, s=(2 * h, 2 * w))
    ac = np.fft.fftshift(ac)
    if not np.isfinite(ac).all() or ac.max() <= 0:
        return np.nan, 0.0
    ac /= ac.max()
    cy, cx = h, w
    rmax = int(min(rmax, h // 2, w // 2))
    yy, xx = np.mgrid[cy - rmax : cy + rmax + 1, cx - rmax : cx + rmax + 1]
    r = np.hypot(yy - cy, xx - cx).astype(int)
    sub = ac[cy - rmax : cy + rmax + 1, cx - rmax : cx + rmax + 1]
    prof = np.bincount(r.ravel(), sub.ravel()) / np.bincount(r.ravel())
    prof = prof[: rmax + 1]
    i = 1
    while i < len(prof) - 1 and prof[i + 1] < prof[i]:
        i += 1
    m = i
    while i < len(prof) - 1 and prof[i + 1] >= prof[i]:
        i += 1
    if i >= len(prof) - 1:
        return np.nan, 0.0
    # sub-pixel parabola through the peak
    a, b, c = prof[i - 1], prof[i], prof[i + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return float(i + d), float(prof[i] - prof[m])
