"""Per-frame noise estimate from the bare-substrate background around the molecule."""

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu


def molecule_mask(frame, smooth=2.0, grow=5):
    """Pixels belonging to (or near) the molecule.

    Both bright (repulsive) and dark (attractive) parts of the molecule deviate
    from the flat substrate level, so the mask thresholds |frame - background level|.
    """
    f = ndimage.gaussian_filter(np.asarray(frame, dtype=float), smooth)
    dev = np.abs(f - np.median(f))
    mask = dev > threshold_otsu(dev)
    mask = ndimage.binary_dilation(mask, iterations=grow)
    return ndimage.binary_fill_holes(mask)  # after dilating: inner dark spots are molecule, not background


def estimate_noise(frame, mask=None, highpass_sigma=2.0):
    """Robust noise sigma (same units as frame) from background pixels.

    A high-pass residual removes slow background variation (plane tilt, long-range
    van der Waals) so that only pixel-scale noise is measured; MAD makes it robust
    to stray adsorbates in the background.
    """
    f = np.asarray(frame, dtype=float)
    if mask is None:
        mask = molecule_mask(f)
    residual = f - ndimage.gaussian_filter(f, highpass_sigma)
    bg = residual[~mask]
    if bg.size < 100:
        raise ValueError("too little background to estimate noise; crop less tightly")
    mad = np.median(np.abs(bg - np.median(bg)))
    # 1.4826 converts MAD to sigma for Gaussian noise
    return 1.4826 * mad / _highpass_gain(highpass_sigma)


def _highpass_gain(sigma):
    """Fraction of white-noise sigma kept by f - gaussian(f, sigma).

    Residual kernel is (delta - g); for white noise its variance is
    sum((delta - g)^2) = 1 - 2*g[0,0] + sum(g^2).
    """
    impulse = np.zeros((8 * int(np.ceil(sigma)) + 1,) * 2)
    c = impulse.shape[0] // 2
    impulse[c, c] = 1.0
    g = ndimage.gaussian_filter(impulse, sigma)
    return np.sqrt(1 - 2 * g[c, c] + np.sum(g ** 2))
