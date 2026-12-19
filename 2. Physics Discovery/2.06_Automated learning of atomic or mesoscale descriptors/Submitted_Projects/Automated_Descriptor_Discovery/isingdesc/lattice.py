"""Unsupervised image -> lattice-of-species conversion.

Nothing about the lattice (period, orientation, number of species) is given:

1. Lattice vectors from the two shortest non-collinear peaks of the image
   autocorrelation, refined by least squares on local intensity maxima.
2. Site intensity = matched-filter (Gaussian-smoothed, background-subtracted) image
   sampled at every lattice point.
3. Number of species chosen by BIC over 1-4 component Gaussian mixtures on the
   site intensities; species labelled 0..K-1 in order of increasing brightness.
"""
import numpy as np
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture


def _autocorr_vectors(img):
    x = ndi.gaussian_filter(img, 1.0) - ndi.gaussian_filter(img, 16)   # suppress white-noise spike
    F = np.fft.fft2(x)
    ac = np.fft.fftshift(np.real(np.fft.ifft2(np.abs(F) ** 2)))
    cy, cx = np.array(ac.shape) // 2
    yy, xx = np.indices(ac.shape)
    far = np.hypot(yy - cy, xx - cx) > 2.5
    mx = (ac == ndi.maximum_filter(ac, size=3)) & (ac > 0.3 * ac[far].max()) & far
    pts = np.argwhere(mx) - [cy, cx]
    d = np.hypot(*pts.T)
    order = np.argsort(d)
    pts = pts[order].astype(float)
    a1 = pts[0]
    for v in pts[1:]:
        if abs(a1[0] * v[1] - a1[1] * v[0]) > 0.5 * np.linalg.norm(a1) * np.linalg.norm(v):
            a2 = v
            break
    # orientation convention: a1 mostly along +x (axis 1), a2 mostly along +y (axis 0)
    A = np.array([a1, a2])
    i_x = np.argmax(np.abs(A[:, 1]))
    a_x, a_y = A[i_x], A[1 - i_x]
    a_x = a_x if a_x[1] > 0 else -a_x
    a_y = a_y if a_y[0] > 0 else -a_y
    return a_y, a_x  # (row-step vector, column-step vector), each as (dy, dx)


def detect_lattice(img, smooth=1.2):
    """Return dict with lattice basis, origin, site positions (nr, nc, 2) and intensities."""
    a_r, a_c = _autocorr_vectors(img)
    B = np.array([a_r, a_c]).T                       # columns: basis vectors (dy, dx)
    period = min(np.linalg.norm(a_r), np.linalg.norm(a_c))
    sm = ndi.gaussian_filter(img, smooth)
    flat = sm - ndi.gaussian_filter(img, 1.5 * period)
    peaks = np.argwhere((sm == ndi.maximum_filter(sm, size=int(0.6 * period) | 1)))
    peaks = peaks.astype(float)
    # origin from circular mean of fractional coordinates
    frac = np.linalg.solve(B, peaks.T).T
    ang = 2 * np.pi * frac
    f0 = np.angle(np.exp(1j * ang).mean(0)) / (2 * np.pi)
    origin = B @ f0
    for _ in range(3):                               # least-squares refinement
        idx = np.round(np.linalg.solve(B, (peaks - origin).T).T)
        res = np.linalg.norm(peaks - origin - idx @ B.T, axis=1)
        ok = res < 0.3 * period
        X = np.column_stack([np.ones(ok.sum()), idx[ok]])
        coef, *_ = np.linalg.lstsq(X, peaks[ok], rcond=None)
        origin, B = coef[0], coef[1:].T
    h, w = img.shape
    idx = np.round(np.linalg.solve(B, (peaks - origin).T).T).astype(int)
    res = np.linalg.norm(peaks - origin - idx @ B.T, axis=1)
    idx = idx[res < 0.3 * period]                    # ignore spurious (e.g. border) maxima
    lo, hi = idx.min(0), idx.max(0)
    ii, jj = np.mgrid[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1]
    pos = origin + np.stack([ii, jj], -1) @ B.T
    m = 0.25 * period
    inside = ((pos[..., 0] >= -m) & (pos[..., 0] <= h - 1 + m) &
              (pos[..., 1] >= -m) & (pos[..., 1] <= w - 1 + m))
    while not inside.all():                          # trim the worst edge row/column
        bad = {'top': (~inside[0]).sum(), 'bottom': (~inside[-1]).sum(),
               'left': (~inside[:, 0]).sum(), 'right': (~inside[:, -1]).sum()}
        side = max(bad, key=bad.get)
        sl = {'top': np.s_[1:], 'bottom': np.s_[:-1], 'left': np.s_[:, 1:], 'right': np.s_[:, :-1]}[side]
        inside, pos = inside[sl], pos[sl]
    inten = ndi.map_coordinates(flat, [pos[..., 0].ravel(), pos[..., 1].ravel()],
                                order=1, mode='nearest').reshape(pos.shape[:2])
    return dict(basis=B, origin=origin, period=period, positions=pos, intensity=inten)


def classify_species(intensity, max_species=4, n_species=None, seed=0):
    """BIC-selected Gaussian mixture on site intensities -> labels (bright = high)."""
    x = intensity.reshape(-1, 1)
    best = None
    ks = [n_species] if n_species else range(1, max_species + 1)
    for k in ks:
        g = GaussianMixture(k, n_init=3, random_state=seed).fit(x)
        bic = g.bic(x)
        if best is None or bic < best[0]:
            best = (bic, g)
    g = best[1]
    order = np.argsort(g.means_.ravel())
    remap = np.empty_like(order); remap[order] = np.arange(len(order))
    post = g.predict_proba(x)[:, order]
    labels = remap[g.predict(x)].reshape(intensity.shape).astype(np.int8)
    return labels, post.reshape(intensity.shape + (len(order),)), g.n_components


def image_to_lattice(img, n_species=None):
    """Full unsupervised pipeline. Returns (labels (nr, nc), info dict)."""
    lat = detect_lattice(img)
    labels, post, k = classify_species(lat['intensity'], n_species=n_species)
    lat.update(labels=labels, posterior=post, n_species=k)
    return labels, lat
