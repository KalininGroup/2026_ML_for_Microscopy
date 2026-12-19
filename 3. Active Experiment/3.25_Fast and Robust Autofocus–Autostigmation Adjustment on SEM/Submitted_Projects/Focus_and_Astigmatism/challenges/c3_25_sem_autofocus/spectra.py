"""Power spectrum of a micrograph in log-polar bins: the only thing the controller reads from an image.

It does not change when the specimen drifts, and the specimen's own spectrum cancels between images of the same field."""
import numpy as np
from sem_fastgym.oob_synth import _spectrum

NR, NA, NPIX = 18, 12, 388
fx, fy = np.broadcast_arrays(np.fft.rfftfreq(NPIX)[None], np.fft.fftfreq(NPIX)[:, None])
_r, _a = np.hypot(fx, fy), np.mod(np.arctan2(fy, fx), np.pi)
EDGES = np.geomspace(1.5 / NPIX, .5, NR + 1)
_k = np.digitize(_r, EDGES) - 1
_id = np.where((_k >= 0) & (_k < NR), _k * NA + np.minimum((_a / np.pi * NA).astype(int), NA - 1), NR * NA).ravel()
_n = np.bincount(_id, minlength=NR * NA + 1)[:-1]
COUNT = _n
_m = lambda v: np.bincount(_id, v.ravel(), minlength=NR * NA + 1)[:-1] / np.maximum(_n, 1)
BASIS = 4 * np.pi ** 2 * np.stack([_m(fx ** 2 + fy ** 2), _m(fx ** 2 - fy ** 2), _m(2 * fx * fy)])  # (3, bins)
RADIUS = _m(_r)


def binned(img):
    """Mean power per pixel in each bin (white noise of variance v gives v everywhere)."""
    return (_m(_spectrum(img)) / NPIX ** 2).astype(np.float32)
