"""M1 - mascaras sinteticas de los 6 tipos de hueco (True = faltante).

Se usan para calibrar la incertidumbre y entrenar la red sobre pixeles que SI conocemos.
Las fracciones se toman de las fracciones reales del manifest de cada tipo.
"""
import numpy as np
from scipy import ndimage as ndi


def _target_pixels(shape, frac):
    return int(round(frac * shape[0] * shape[1]))


def scan_lines(shape, frac, rng):
    h, w = shape
    n = max(1, int(round(frac * h)))
    rows = rng.choice(h, size=n, replace=False)
    m = np.zeros(shape, bool)
    m[rows, :] = True
    return m


def random_lines(shape, frac, rng):
    h, w = shape
    m = np.zeros(shape, bool)
    target = _target_pixels(shape, frac)
    yy, xx = np.mgrid[0:h, 0:w]
    while m.sum() < target:
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        ang = rng.uniform(0, np.pi)
        length = rng.uniform(0.3, 1.0) * max(h, w)
        width = rng.uniform(0.6, 1.6)
        dy, dx = np.sin(ang), np.cos(ang)
        t = (yy - cy) * dy + (xx - cx) * dx
        d = np.abs(-(yy - cy) * dx + (xx - cx) * dy)
        m |= (np.abs(t) <= length / 2) & (d <= width)
    return m


def lakes(shape, frac, rng):
    """Regiones grandes e irregulares: ruido suave umbralizado."""
    noise = ndi.gaussian_filter(rng.standard_normal(shape), sigma=max(shape) / 14)
    thr = np.quantile(noise, 1.0 - frac)
    return noise >= thr


def blobs(shape, frac, rng):
    h, w = shape
    m = np.zeros(shape, bool)
    target = _target_pixels(shape, frac)
    yy, xx = np.mgrid[0:h, 0:w]
    while m.sum() < target:
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        r = rng.uniform(1.5, 5.0)
        m |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    return m


def dropped_pixels(shape, frac, rng):
    m = np.zeros(shape, bool)
    n = _target_pixels(shape, frac)
    idx = rng.choice(shape[0] * shape[1], size=n, replace=False)
    m.flat[idx] = True
    return m


def cutoff(shape, frac, rng):
    """El escaneo se detuvo: faltan las ultimas filas."""
    h = shape[0]
    n = max(1, int(round(frac * h)))
    m = np.zeros(shape, bool)
    m[h - n:, :] = True
    return m


GENERATORS = {
    "scan_lines": scan_lines,
    "random_lines": random_lines,
    "lakes": lakes,
    "blobs": blobs,
    "dropped_pixels": dropped_pixels,
    "cutoff": cutoff,
}


def make_mask(kind, shape, frac, rng):
    return GENERATORS[kind](shape, frac, rng).astype(bool)


def synthetic_split(img_known, kind, frac, rng, tries=20):
    """Crea un hueco sintetico sobre pixeles conocidos de una imagen (con NaN en huecos reales).

    Devuelve (masked, syn_mask): `syn_mask` solo contiene pixeles que antes eran conocidos,
    asi hay verdad local para evaluar. Reintenta si el hueco cae casi todo en zona ya faltante.
    """
    real_missing = np.isnan(img_known)
    for _ in range(tries):
        m = make_mask(kind, img_known.shape, frac, rng)
        syn = m & ~real_missing
        if syn.sum() >= max(20, 0.5 * m.sum()):
            masked = img_known.copy()
            masked[syn] = np.nan
            return masked, syn
    masked = img_known.copy()
    masked[syn] = np.nan
    return masked, syn
