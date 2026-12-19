from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
import matplotlib


def to_rgb(img):
    g = np.clip(img, 0, 1)
    return np.stack([g, g, g], -1)


def overlay(img, mask, color=(1.0, 0.2, 0.2), alpha=0.45, contour=False):
    rgb = to_rgb(img)
    m = mask & ~ndi.binary_erosion(mask) if contour else mask
    for c in range(3):
        rgb[..., c] = np.where(m, (1 - alpha) * rgb[..., c] + alpha * color[c], rgb[..., c])
    return rgb


def heat(arr, vmax=None, cmap="magma"):
    v = vmax if vmax is not None else (arr.max() if arr.max() > 0 else 1.0)
    return matplotlib.colormaps[cmap](np.clip(arr / v, 0, 1))[..., :3]


def blend_heat(img, arr, alpha=0.6, vmax=None, cmap="magma"):
    a = np.clip(arr / (vmax or (arr.max() if arr.max() > 0 else 1.0)), 0, 1)[..., None]
    return (1 - alpha * a) * to_rgb(img) + alpha * a * heat(arr, vmax, cmap)
