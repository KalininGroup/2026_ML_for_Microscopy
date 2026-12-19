"""P7: image-only per-pixel features and segmenters for 3.19 (reliable-sem). Labels used only for training ROIs."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from reliable_sem.core import normalize

DS = 2  # work at 512x512, upsample masks for IoU
SIGMAS = (1, 2, 4, 8, 16, 32)


def down(a, ds=DS):
    h, w = a.shape
    return a[: h // ds * ds, : w // ds * ds].reshape(h // ds, ds, w // ds, ds).mean((1, 3))


def up(mask, shape, ds=DS):
    m = np.repeat(np.repeat(mask, ds, 0), ds, 1)
    out = np.zeros(shape, dtype=m.dtype)
    out[: m.shape[0], : m.shape[1]] = m
    return out


def filter_bank(image):
    """ilastik-style multi-scale features on the per-image 1/99-percentile normalized image."""
    a = down(normalize(image))
    feats = [a]
    for s in SIGMAS:
        g = ndi.gaussian_filter(a, s)
        feats.append(g)
        feats.append(ndi.gaussian_laplace(a, s))
        feats.append(ndi.gaussian_gradient_magnitude(a, s))
        # local std at scale s
        feats.append(np.sqrt(np.maximum(ndi.gaussian_filter(a * a, s) - g * g, 0)))
        # hessian eigenvalues
        hxx = ndi.gaussian_filter(a, s, order=(0, 2))
        hyy = ndi.gaussian_filter(a, s, order=(2, 0))
        hxy = ndi.gaussian_filter(a, s, order=(1, 1))
        tmp = np.sqrt((hxx - hyy) ** 2 / 4 + hxy**2)
        feats.append((hxx + hyy) / 2 + tmp)
        feats.append((hxx + hyy) / 2 - tmp)
    # rank features of the smoothed image (robust to global gain/offset across specimens)
    for s in (2, 8):
        g = ndi.gaussian_filter(a, s)
        feats.append(np.argsort(np.argsort(g.ravel())).reshape(g.shape) / g.size)
    return np.stack(feats, -1).astype(np.float32)
