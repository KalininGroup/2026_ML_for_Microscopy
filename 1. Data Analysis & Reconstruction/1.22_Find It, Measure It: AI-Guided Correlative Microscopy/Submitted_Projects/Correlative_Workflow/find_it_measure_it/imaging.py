"""Image registration functions. The first five come from studies/probe_rigor.py, with package names."""

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi


def masked_ncc(fixed, moving, fixed_mask, moving_mask, min_frac=0.35) -> np.ndarray:
    """Pearson r map (Padfield, 2012) for every integer position of the origin of `moving` on the grid of `fixed`.
    r[i, j] corresponds to the origin (i − (h − 1), j − (w − 1)), with (h, w) the shape of `moving`; NaN where the valid
    overlapping part is less than min_frac of the moving mask."""
    H, W = fixed.shape
    h, w = moving.shape
    shape = (H + h - 1, W + w - 1)
    fs = [sfft.next_fast_len(s, real=True) for s in shape]
    fm, mm = fixed_mask.astype(float), moving_mask.astype(float)
    f, m = np.where(fixed_mask, fixed, 0.0), np.where(moving_mask, moving, 0.0)

    def xc(a, b):
        A = sfft.rfft2(a, fs, workers=-1)
        B = sfft.rfft2(b[::-1, ::-1], fs, workers=-1)
        return sfft.irfft2(A * B, fs, workers=-1)[: shape[0], : shape[1]]

    N = xc(fm, mm)
    sF, sM = xc(f, mm), xc(fm, m)
    num = xc(f, m) - sF * sM / np.maximum(N, 1)
    vF = xc(f * f, mm) - sF**2 / np.maximum(N, 1)
    vM = xc(fm, m * m) - sM**2 / np.maximum(N, 1)
    r = num / np.sqrt(np.clip(vF, 1e-12, None) * np.clip(vM, 1e-12, None))
    r[N < min_frac * mm.sum()] = np.nan
    return r


def peaks(r: np.ndarray, y0: int, x0: int, radius=12, n=2) -> list[tuple[int, int, float]]:
    """The n best peaks (y, x, r) of the map, with (y, x) = index + (y0, x0); each one outside the radius (px) of the
    previous ones. The second is the competitor outside the main lobe. The peak z comes from peak_z."""
    rr = np.where(np.isfinite(r), r, -np.inf)
    yy, xx = np.ogrid[: r.shape[0], : r.shape[1]]
    output = []
    for _ in range(n):
        i, j = np.unravel_index(np.argmax(rr), rr.shape)
        output.append((int(i + y0), int(j + x0), float(rr[i, j])))
        rr = np.where((yy - i) ** 2 + (xx - j) ** 2 > radius**2, rr, -np.inf)
    return output


def band_pass(a, mask, s1: float, s2: float) -> np.ndarray:
    """Band-pass by normalized convolution, which does not leak the mask."""
    a0 = np.where(mask, a, 0.0)
    m = mask.astype(float)
    g = lambda u, s: ndi.gaussian_filter(u, s, mode="constant")
    lo1 = g(a0, s1) / np.maximum(g(m, s1), 1e-6)
    lo2 = g(a0, s2) / np.maximum(g(m, s2), 1e-6)
    return lo1 - lo2


def pearson(u, v, m) -> float:
    """Pearson correlation coefficient between `u` and `v` restricted to the mask `m`."""
    return float(np.corrcoef(u[m], v[m])[0, 1])


def place(a, rotation_deg, scale_y, scale_x, oy, ox, shape) -> np.ndarray:
    """Resamples `a`, rotates and places it with origin (oy, ox) on a `shape` grid; outside is NaN."""
    b = ndi.zoom(a, (scale_y, scale_x), order=1)
    if rotation_deg:
        b = ndi.rotate(b, rotation_deg, reshape=False, order=1, mode="constant", cval=np.nan)
    A = np.full(shape, np.nan)
    ys, xs = max(0, oy), max(0, ox)
    ye, xe = min(shape[0], oy + b.shape[0]), min(shape[1], ox + b.shape[1])
    if ye > ys and xe > xs:
        A[ys:ye, xs:xe] = b[ys - oy : ye - oy, xs - ox : xe - ox]
    return A


def peak_z(r: np.ndarray, value: float) -> float:
    """Peak height in map standard deviations above the median: the z of probe_rigor.peaks."""
    finite_values = r[np.isfinite(r)]
    return float((value - np.median(finite_values)) / (finite_values.std() + 1e-12))


def subpixel(r: np.ndarray, i: int, j: int) -> tuple[float, float]:
    """Subpixel offset of peak (i, j) via three-point parabola on each axis, limited to half a pixel."""

    def parabola(a, b, c):
        d = a - 2 * b + c
        return 0.0 if not np.isfinite(d) or d >= 0 else 0.5 * (a - c) / d

    dy = parabola(r[i - 1, j], r[i, j], r[i + 1, j]) if 0 < i < r.shape[0] - 1 else 0.0
    dx = parabola(r[i, j - 1], r[i, j], r[i, j + 1]) if 0 < j < r.shape[1] - 1 else 0.0
    return float(np.clip(dy, -0.5, 0.5)), float(np.clip(dx, -0.5, 0.5))


def peak_width(r: np.ndarray, i: int, j: int) -> float:
    """σ of peak (i, j) in px, as a Gaussian with the same area above half height over the map median."""
    rr = np.where(np.isfinite(r), r, -np.inf)
    half_height = (rr[i, j] + np.median(r[np.isfinite(r)])) / 2
    labels, _ = ndi.label(rr >= half_height)
    area = (labels == labels[i, j]).sum()
    return float(np.sqrt(area / np.pi) / np.sqrt(2 * np.log(2)))
