"""Edge-site brightness across a tip-height stack.

Sites are the protrusions of the molecule outline (for a triangulene: the three
corners). First-pass measurement only: brightness is in units of each frame's own
noise sigma, so frames whose contrast was exported on different scales stay comparable.
"""

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks
from skimage.filters import threshold_otsu
from skimage.measure import label

from .noise import estimate_noise


def foreground(stack, smooth=2.0):
    """Mask of the molecule (including its dark halo) from the whole aligned stack."""
    dev = np.zeros(stack.shape[1:])
    for f in stack:
        z = (f - np.median(f)) / f.std()
        dev += np.abs(ndimage.gaussian_filter(z, smooth))
    mask = dev > threshold_otsu(dev)
    lab = label(mask)
    mask = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return ndimage.binary_fill_holes(mask)


def outline_radius(mask, nbins=180):
    """Centroid and farthest mask radius per angle bin (circularly smoothed)."""
    cy, cx = ndimage.center_of_mass(mask)
    ys, xs = np.nonzero(mask)
    ang = np.arctan2(ys - cy, xs - cx)
    rad = np.hypot(ys - cy, xs - cx)
    idx = ((ang + np.pi) / (2 * np.pi) * nbins).astype(int) % nbins
    R = np.zeros(nbins)
    np.maximum.at(R, idx, rad)
    return (cy, cx), ndimage.gaussian_filter1d(R, 2, mode="wrap")


def find_sites(R, n_sites=None, min_prominence=0.08):
    """Angles (radians) of outline protrusions, strongest first."""
    nbins = len(R)
    peaks, props = find_peaks(np.tile(R, 3), prominence=min_prominence * R.mean(),
                              distance=nbins // 12)
    keep = (peaks >= nbins) & (peaks < 2 * nbins)
    peaks, prom = peaks[keep] - nbins, props["prominences"][keep]
    order = np.argsort(prom)[::-1]
    if n_sites:
        order = order[:n_sites]
    return (peaks[order] + 0.5) / nbins * 2 * np.pi - np.pi, peaks[order]


def find_bright_sites(stack, centre, R, n_sites=3, nbins=180):
    """Angles of the brightest spots around the centre, for molecules whose outline has no
    corners (unsubstituted core). Uses the stack-mean of the positive, noise-normalised
    signal, so it needs bright (repulsive) features and n_sites given."""
    cy, cx = centre
    yy, xx = np.indices(stack.shape[1:])
    ang = np.arctan2(yy - cy, xx - cx)
    rad = np.hypot(yy - cy, xx - cx)
    m = np.zeros(stack.shape[1:])
    for f in stack:
        g = ndimage.gaussian_filter(f, 2.0)
        m += np.clip((g - np.median(g)) / g.std(), 0, None)
    inside = (rad > 0.3 * R.mean()) & (rad < R.mean())
    idx = ((ang + np.pi) / (2 * np.pi) * nbins).astype(int) % nbins
    prof = np.zeros(nbins)
    np.maximum.at(prof, idx[inside], m[inside])
    prof = ndimage.gaussian_filter1d(prof, 2, mode="wrap")
    peaks, props = find_peaks(np.tile(prof, 3), prominence=0.0, distance=nbins // 6)
    keep = (peaks >= nbins) & (peaks < 2 * nbins)
    peaks, prom = peaks[keep] - nbins, props["prominences"][keep]
    peaks = peaks[np.argsort(prom)[::-1][:n_sites]]
    return (peaks + 0.5) / nbins * 2 * np.pi - np.pi, peaks


def site_brightness(stack, centre, R, angles, wedge_deg=6.0, r_lo=0.6):
    """Per frame and site: max of the smoothed frame (noise sigma units above background)
    inside a wedge from r_lo*R to R, plus the same for a core reference.

    Returns (site_values[frame, site], core_values[frame], noise[frame]).
    """
    cy, cx = centre
    yy, xx = np.indices(stack.shape[1:])
    ang = np.arctan2(yy - cy, xx - cx)
    rad = np.hypot(yy - cy, xx - cx)
    nbins = len(R)
    Rmean = R.mean()
    core = rad < 0.5 * Rmean
    outside = ~ndimage.binary_dilation(foreground(stack), iterations=10)

    sites = np.zeros((len(stack), len(angles)))
    cores = np.zeros(len(stack))
    noises = np.zeros(len(stack))
    wedges = []
    for a in angles:
        dang = np.abs((ang - a + np.pi) % (2 * np.pi) - np.pi)
        Ra = R[int((a + np.pi) / (2 * np.pi) * nbins) % nbins]
        wedges.append((dang < np.radians(wedge_deg)) & (rad > r_lo * Ra) & (rad < Ra))
    for k, f in enumerate(stack):
        noises[k] = estimate_noise(f, mask=~outside)
        z = (ndimage.gaussian_filter(f, 1.0) - np.median(f[outside])) / noises[k]
        cores[k] = np.percentile(z[core], 90)
        sites[k] = [z[w].max() for w in wedges]
    return sites, cores, noises, wedges
