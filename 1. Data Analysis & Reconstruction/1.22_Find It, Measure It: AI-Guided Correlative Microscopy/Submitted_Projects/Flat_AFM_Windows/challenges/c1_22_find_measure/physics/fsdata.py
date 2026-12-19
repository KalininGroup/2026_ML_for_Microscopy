"""Loading of the three FusionScope packages and the few image operations shared by all steps.

Conventions: arrays are [row, column]; x grows to the right, y grows downwards; lengths are in micrometres.
"""
import os
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter, shift
from scipy.fft import dctn, idctn

ROOT = os.environ.get("QD_DATA", "data/1.22")
OUT = os.environ.get("QD_OUT", "outputs/1.22")
BR = "brass/data/Brass/"
PO = "polymer/data/Polymer/"
WI = "wire/data/Superconducting_Wire/AFM_SEM_EDS/"
QUADS = ["NE", "NW", "SE", "SW"]

# field of the SEM image and of the AFM image, from the sidecar files: (x0, y0, width, height) in um
FIELDS = {
    "brass": dict(sem=(516.8656, -266.4344, 27.8688, 27.8688), afm=(505.0, -256.7999, 24.0128, 24.0808),
                  eds=(508.6, -269.6, 40.0, 40.0),
                  q=BR + "SEM_BSD_AFM/bsd_{}.tif", lower=False, se=BR + "SEM_BSD_AFM/sem_secondary_electron.tif",
                  sfs=BR + "SEM_BSD_AFM/height_shape_from_shading_processed.tif",
                  trace=BR + "SEM_BSD_AFM/afm_height_trace_acquired.tif",
                  retrace=BR + "SEM_BSD_AFM/afm_height_retrace_acquired.tif"),
    "polymer_fine": dict(sem=(-534.6, -78.9, 40.0, 40.0), afm=(-525.6, -69.789, 21.9888, 22.0104),
                         q=PO + "fine_area/SEM_BSD_AFM/bsd_{}.tif", lower=True,
                         se=PO + "fine_area/SEM_BSD_AFM/sem_se_7p5kV.tif",
                         sfs=PO + "fine_area/SEM_BSD_AFM/bsd_height_shape_from_shading.tif",
                         trace=PO + "fine_area/SEM_BSD_AFM/fire_topography_trace.tif",
                         retrace=PO + "fine_area/SEM_BSD_AFM/fire_topography_retrace.tif"),
    "polymer_broad": dict(sem=(-715.1297, 33.4703, 34.0594, 34.0594), afm=(-704.8672, 42.3280, 21.9888, 22.0104),
                          q=PO + "broad_area/SEM_BSD_AFM/bsd_{}_broad.tif", lower=True,
                          se=PO + "broad_area/SEM_BSD_AFM/sem_se_broad.tif",
                          sfs=PO + "broad_area/SEM_BSD_AFM/bsd_height_broad.tif",
                          trace=PO + "broad_area/SEM_BSD_AFM/afm_topography_trace.tif",
                          retrace=PO + "broad_area/SEM_BSD_AFM/afm_topography_retrace.tif"),
}


def read(path):
    """Read a TIFF as float; the few missing first lines are filled with the column value below them."""
    a = tifffile.imread(os.path.join(ROOT, path)).astype(float)
    bad = np.isnan(a)
    if bad.any() and not bad.all():
        for r in np.where(bad.any(1))[0][::-1]:
            a[r, bad[r]] = a[r + 1, bad[r]]
    return a


def level(a, lines=True):
    """Remove the mean plane and, for AFM images only, the offset of each scan line (drift). SEM maps have no such offset: lines=False."""
    if lines:
        a = a - np.median(a, axis=1, keepdims=True)
    y, x = np.mgrid[:a.shape[0], :a.shape[1]]
    A = np.c_[x.ravel(), y.ravel(), np.ones(a.size)]
    return a - (A @ np.linalg.lstsq(A, a.ravel(), rcond=None)[0]).reshape(a.shape)


def lag(a, b, reach=20):
    """Shift of b against a along the scan line, in pixels, from the correlation of details of about 0.5-5 um."""
    a, b = (band(level(x), 2, 20)[:, reach:-reach] if i else band(level(x), 2, 20) for i, x in enumerate((a, b)))
    c = np.array([ncc(a[:, reach + s:a.shape[1] - reach + s], b) for s in range(-reach, reach + 1)]); k = int(np.clip(c.argmax(), 1, 2 * reach - 1))
    return -float(k - reach + 0.5 * (c[k - 1] - c[k + 1]) / (c[k - 1] - 2 * c[k] + c[k + 1]))


def afm(trace, retrace):
    """One height from the two directions of the scan. Retrace lies behind trace by the lag: each is moved back by half of it before the mean."""
    t, r = median_filter(trace, 3), median_filter(retrace, 3); s = lag(t, r)
    t, r = shift(t, (0, s / 2), order=1, mode="nearest"), shift(r, (0, -s / 2), order=1, mode="nearest")
    return 0.5 * (t + r), 0.5 * (t - r), s


def load(name):
    f = FIELDS[name]; tr, re = read(f["trace"]), read(f["retrace"]); h, half, s = afm(tr, re)
    q = np.stack([read(f["q"].format(k.lower() if f["lower"] else k)) for k in QUADS])
    return dict(name=name, q=q, se=read(f["se"]), sfs=read(f["sfs"]), trace=tr, retrace=re, h=h, noise=half, lag=s,
                px=f["sem"][2] / q.shape[2], afm_px=(f["afm"][2] / 500, f["afm"][3] / 500),
                nominal=((f["afm"][0] - f["sem"][0]) * q.shape[2] / f["sem"][2],
                         (f["afm"][1] - f["sem"][1]) * q.shape[1] / f["sem"][3]))


def band(a, s1, s2):
    """Band-pass: details between about s1 and s2 pixels (Gaussian sigmas)."""
    return gaussian_filter(a, s1) - gaussian_filter(a, s2)


def ncc(a, b, m=None):
    if m is not None:
        a, b = a[m], b[m]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))


def warp(img, T, shape=(500, 500)):
    """Sample `img` (SEM grid) at the AFM pixels: T = [[a, b, tx], [c, d, ty]] maps AFM (x, y) to SEM (x, y)."""
    y, x = np.mgrid[:shape[0], :shape[1]]
    X = T[0][0] * x + T[0][1] * y + T[0][2]
    Y = T[1][0] * x + T[1][1] * y + T[1][2]
    inside = (X >= 0) & (Y >= 0) & (X <= img.shape[1] - 1) & (Y <= img.shape[0] - 1)
    return map_coordinates(img, [Y, X], order=1, mode="nearest"), inside


def integrate(gx, gy, px):
    """Height whose slopes are closest to (gx, gy) in the least-squares sense (Poisson equation, free borders)."""
    h, w = gx.shape
    f = np.zeros((h, w))
    # divergence with forward slopes placed between the pixels
    mx = 0.5 * (gx[:, 1:] + gx[:, :-1]) * px[0]
    my = 0.5 * (gy[1:] + gy[:-1]) * px[1]
    wx, wy = 1 / px[0] ** 2, 1 / px[1] ** 2
    f[:, :-1] += mx * wx; f[:, 1:] -= mx * wx
    f[:-1] += my * wy; f[1:] -= my * wy
    kx = 2 - 2 * np.cos(np.pi * np.arange(w) / w)
    ky = 2 - 2 * np.cos(np.pi * np.arange(h) / h)
    den = kx[None] * wx + ky[:, None] * wy
    den[0, 0] = 1
    F = dctn(f, norm="ortho") / den
    F[0, 0] = 0
    return -idctn(F, norm="ortho")
