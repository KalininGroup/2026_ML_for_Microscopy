"""Non-destructive preprocessing: every function returns new arrays; inputs are never modified."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi


def normalise(image, p_low=1.0, p_high=99.0):
    x = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(x, [p_low, p_high])
    return np.clip((x - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


def gradient_magnitude(img, sigma=1.0):
    return ndi.gaussian_gradient_magnitude(img, sigma).astype(np.float32)


def estimate_noise_sigma(img):
    """Robust noise estimate: MAD of the residual after Gaussian smoothing."""
    d = img - ndi.gaussian_filter(img, 1.5)
    return float(1.4826 * np.median(np.abs(d - np.median(d))))


def local_contrast(img, size=9):
    m = ndi.uniform_filter(img, size)
    v = np.clip(ndi.uniform_filter(img * img, size) - m * m, 0, None)
    return np.sqrt(v)


def image_quality(img, sigma=1.0):
    noise = estimate_noise_sigma(img)
    sm = ndi.gaussian_filter(img, 2.0)
    return {
        "noise_sigma": noise,
        "snr_proxy": float(sm.std() / (noise + 1e-8)),
        "mean_local_contrast": float(local_contrast(img).mean()),
        "mean_gradient": float(gradient_magnitude(img, sigma).mean()),
    }
