"""Loading the real challenge images and their masks."""
from __future__ import annotations

from pathlib import Path

import imageio.v3 as iio
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw_download" / "AI_DIC"

PAIRS = {
    # name: (reference, deformed, info-bar rows to drop, nominal magnification)
    "bmp_x2500": ("Referenz 2500 oben.bmp", "Test 78k oben2500.bmp", 0, "x2500"),
    "tif_x1000": ("Referenz oben.tif", "Test 1634N oben.tif", 210, "x1000"),
}
# pixel size: TIF measured from its 10 um scale bar (276 px); BMP estimated assuming the same
# SEM field-of-view convention (x2500, 2048 px wide) -> 111.8 um / 2.5 / 2048 px.
UM_PER_PX = {"tif_x1000": 10.0 / 276.0, "bmp_x2500": 3072 * (10.0 / 276.0) / 2.5 / 2048}


def load_gray(path) -> np.ndarray:
    a = iio.imread(path)
    if a.ndim == 3:
        a = a[..., 0]
    return a.astype(np.uint8)


def load_pair(name: str):
    r, d, bar, _ = PAIRS[name]
    ref, deff = load_gray(RAW / r), load_gray(RAW / d)
    if bar:
        ref, deff = ref[:-bar], deff[:-bar]
    return ref, deff


def feature_mask(img: np.ndarray, dark_thr: int = 30, grow: int = 25) -> np.ndarray:
    """True where the image is usable texture: excludes the dark fiducial X, dark cracks and
    saturated regions (dilated)."""
    sm = ndi.gaussian_filter(img.astype(np.float32), 3)
    bad = (sm < dark_thr) | (sm > 250)
    bad = ndi.binary_opening(bad, iterations=2)
    bad = ndi.binary_dilation(bad, iterations=grow)
    return ~bad


def noise_sigma(img: np.ndarray) -> float:
    """Immerkaer (1996) fast noise standard deviation estimate, in grey levels."""
    r = img.astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    s = np.abs(ndi.convolve(r, k))[1:-1, 1:-1].sum()
    return float(np.sqrt(np.pi / 2) * s / (6 * (r.shape[0] - 2) * (r.shape[1] - 2)))


def preprocess(ref: np.ndarray, deff: np.ndarray, thr: float = 8.0, sigma: float = 1.5):
    """Noise-adaptive pre-filter applied identically for every method: if the estimated noise
    exceeds `thr` grey levels (training covered up to ~7.6), smooth both images with a Gaussian.
    Returns float32 images in [0,1] and a dict describing what was done."""
    n = max(noise_sigma(ref), noise_sigma(deff))
    a, b = ref.astype(np.float32) / 255, deff.astype(np.float32) / 255
    info = {"noise_sigma_grey": round(n, 2), "prefilter_sigma_px": 0.0}
    if n > thr:
        a, b = ndi.gaussian_filter(a, sigma), ndi.gaussian_filter(b, sigma)
        info["prefilter_sigma_px"] = sigma
    return a.astype(np.float32), b.astype(np.float32), info
