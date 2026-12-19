# -*- coding: utf-8 -*-
"""NumPy/SciPy-only per-line morphology core for submission_v7 (3.10).

Vendored from `submission/detector.py` (official-baseline-compatible maths), with
the 1-D opening implemented through scipy.ndimage.grey_erosion / grey_dilation
(verified identical to `opening_1d`: maxdiff 0.0 on real rows and all 12 rungs;
~6x faster on 5 nm rows that need 5x Catmull upsampling).

Also carries level_image / cone_sphere_kernel / erode_rows / isotonic helpers.
No sklearn / pandas / joblib / torch imports.
"""
import numpy as np
from scipy.ndimage import grey_erosion, grey_dilation

N_CLASSES = 5
RADII_NM = tuple(float(round(3.0 * 1.3 ** i, 2)) for i in range(12))
_LOG_RADII = np.log(RADII_NM)
CONFIG = {
    "work_step_nm": 1.0, "cap_fraction": 0.6, "noise_sigmas": 5.0, "residual_floor_nm": 0.25,
    "count": 3, "window": 96, "quantile": 0.25, "reference_quantile": 0.9,
    "score_at_half": 0.5252, "radius_gain": 1.14, "erosion_depth_nm": 12.0, "erosion_gain": 1.0,
}

# per-pitch cache of (cap profile element, footprint) per rung
_CAP_CACHE = {}


def cap_profile(radius_nm, step_nm, fraction=0.6):
    half = max(1, int(fraction * radius_nm / step_nm))
    x = np.arange(-half, half + 1) * float(step_nm)
    return -(radius_nm - np.sqrt(np.maximum(radius_nm ** 2 - x ** 2, 0.0)))


def cap_profiles_for(step_nm, fraction=0.6):
    key = (round(float(step_nm), 9), round(float(fraction), 9))
    got = _CAP_CACHE.get(key)
    if got is None:
        got = []
        for radius in RADII_NM:
            el = np.ascontiguousarray(cap_profile(radius, step_nm, fraction), dtype=np.float64)
            got.append((el, np.ones(el.size, dtype=bool)))
        _CAP_CACHE[key] = got
    return got


def combine_channels(row_trace, row_retrace):
    trace = np.asarray(row_trace, dtype=np.float64)
    retrace = np.asarray(row_retrace, dtype=np.float64)
    difference = trace - retrace
    offset = np.median(difference)
    spread = np.median(np.abs(difference - offset))
    return np.minimum(trace, retrace + offset), 1.4826 * spread / np.sqrt(2.0)


def upsample(z, factor):
    n = z.size
    padded = np.concatenate([[2 * z[0] - z[1]], z, [2 * z[-1] - z[-2]], [3 * z[-1] - 2 * z[-2]]])
    position = np.arange((n - 1) * factor + 1) / factor
    i = np.minimum(position.astype(int), n - 2)
    t = position - i
    p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
    return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                  + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)


def opening_1d_fast(z, el, footprint):
    """Grayscale opening: erosion(element) then dilation(element[::-1]) with edge padding."""
    er = grey_erosion(z, footprint=footprint, structure=el, mode="nearest")
    return grey_dilation(er, footprint=footprint, structure=el[::-1], mode="nearest")


def lr_rich(row_trace, row_retrace, pixel_size_nm, config=CONFIG):
    """Official apparent_log_radius + residual levels at each radius rung.

    Identical outputs to detector_v6.lr_rich (same float64 arithmetic).
    Returns (lr, levels[12], sigma, threshold).
    """
    z, sigma = combine_channels(row_trace, row_retrace)
    factor = max(1, int(round(pixel_size_nm / config["work_step_nm"])))
    if factor > 1:
        z = upsample(z, factor)
    step = pixel_size_nm / factor
    threshold = max(config["noise_sigmas"] * sigma, config["residual_floor_nm"])
    kth = config["count"] * factor
    previous = 0.0
    levels = np.full(len(RADII_NM), np.nan)
    caps = cap_profiles_for(step, config["cap_fraction"])
    for i in range(len(RADII_NM)):
        el, fp = caps[i]
        residual = z - opening_1d_fast(z, el, fp)
        level = np.partition(residual, -kth)[-kth]
        levels[i] = level
        if level > threshold:
            if i == 0:
                lr = float(_LOG_RADII[0])
            else:
                part = (threshold - previous) / (level - previous)
                lr = float(_LOG_RADII[i - 1] + part * (_LOG_RADII[i] - _LOG_RADII[i - 1]))
            return lr, levels, float(sigma), float(threshold)
        previous = max(level, 0.0)
    return float("nan"), levels, float(sigma), float(threshold)


# --------------------------------------------------------------------------- #
# leveling / erosion (same maths as recon_v7.py and the official baseline)
# --------------------------------------------------------------------------- #
def cone_sphere_kernel(radius_nm, pixel_size_nm, depth_nm, half_angle_deg=15.0):
    angle = np.radians(half_angle_deg)
    tangent = radius_nm * np.cos(angle)
    cap_depth = radius_nm * (1.0 - np.sin(angle))
    if depth_nm <= cap_depth:
        reach = np.sqrt(depth_nm * (2.0 * radius_nm - depth_nm))
    else:
        reach = tangent + (depth_nm - cap_depth) * np.tan(angle)
    half = int(np.floor(reach / pixel_size_nm))
    axis = np.arange(-half, half + 1) * float(pixel_size_nm)
    r = np.hypot(axis[None, :], axis[:, None])
    cap = radius_nm - np.sqrt(radius_nm ** 2 - np.minimum(r, tangent) ** 2)
    return -(cap + np.maximum(r - tangent, 0.0) / np.tan(angle))


def erode_rows(image, radius_per_line, pixel_size_nm, depth_nm, half_angle_deg=15.0):
    """Villarrubia erosion with per-source-row tip kernels (grouped by constant radius)."""
    image = np.asarray(image, dtype=np.float64)
    ny, nx = image.shape
    surface = image.copy()
    radii = np.asarray(radius_per_line, dtype=np.float64)
    start = 0
    while start < ny:
        stop = start + 1
        while stop < ny and radii[stop] == radii[start]:
            stop += 1
        kernel = cone_sphere_kernel(radii[start], pixel_size_nm, depth_nm, half_angle_deg)
        half = kernel.shape[0] // 2
        for i, j in np.argwhere(kernel >= -depth_nm):
            u, v = j - half, i - half
            if u == 0 and v == 0:
                continue
            y_lo, y_hi = max(start, v), min(stop, ny + v)
            x_lo, x_hi = max(0, u), min(nx, nx + u)
            if y_lo >= y_hi or x_lo >= x_hi:
                continue
            target = surface[y_lo - v:y_hi - v, x_lo - u:x_hi - u]
            np.minimum(target, image[y_lo:y_hi, x_lo:x_hi] - kernel[i, j], out=target)
        start = stop
    return surface


def level_image(trace, retrace):
    rows = [combine_channels(a, b)[0] for a, b in zip(trace, retrace)]
    z = np.array(rows, dtype=np.float64)
    steps = np.median(np.diff(z, axis=0), axis=1)
    z[1:] -= np.cumsum(steps)[:, None]
    x = np.linspace(-1.0, 1.0, z.shape[1])
    column = np.median(z, axis=0)
    keep = np.ones(x.size, dtype=bool)
    for _ in range(3):
        fit = np.polyfit(x[keep], column[keep], 2)
        error = column - np.polyval(fit, x)
        spread = 1.4826 * np.median(np.abs(error[keep] - np.median(error[keep]))) + 1e-9
        keep = np.abs(error - np.median(error[keep])) < 3.0 * spread
        if keep.sum() < x.size // 4:
            keep[:] = True
            break
    z -= np.polyval(np.polyfit(x[keep], column[keep], 2), x)[None, :]
    return z


def isotonic_increasing(values):
    blocks = []
    for value in values:
        blocks.append([float(value), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            mean, weight = blocks.pop()
            blocks[-1][0] = (blocks[-1][0] * blocks[-1][1] + mean * weight) / (blocks[-1][1] + weight)
            blocks[-1][1] += weight
    return np.concatenate([np.full(int(w), m) for m, w in blocks])
