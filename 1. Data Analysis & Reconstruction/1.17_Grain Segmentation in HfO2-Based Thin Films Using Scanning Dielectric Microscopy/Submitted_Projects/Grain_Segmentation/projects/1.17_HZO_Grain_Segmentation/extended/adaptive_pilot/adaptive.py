"""Input-only diagnostics and inference rules in native pixel units."""

import numpy as np
from scipy import ndimage as ndi
from scipy import signal
from skimage.filters import sobel

GRID = {
    "A8": (1, None, 9, 8),
    "A16": (1, None, 9, 16),
    "A32": (1, None, 9, 32),
    "legacy": (1, 0.12, 0, 0),
    "fixed": (1.5, 0.20, 6, 0),
    "S1": (1, 0.20, 6, 0),
    "S2": (2, 0.20, 6, 0),
    "H1": (1.5, 0.12, 6, 0),
    "H2": (1.5, 0.28, 6, 0),
    "D0": (1.5, 0.20, 0, 0),
    "D9": (1.5, 0.20, 9, 0),
}


def detrend(image):
    y, x = np.indices(image.shape, dtype=float)
    y -= y.mean()
    x -= x.mean()
    return (
        image
        - image.mean()
        - x * (x * image).sum() / (x * x).sum()
        - y * (y * image).sum() / (y * y).sum()
    )


def length(im):
    h, w = im.shape
    a = detrend(im)
    if a.var() < 1e-10:
        return np.nan, np.nan
    ac = signal.fftconvolve(a, a[::-1, ::-1], mode="full")[h - 1 :, w - 1 :] / a.var()

    def cross(v):
        idx = np.flatnonzero(v < 1 / np.e)
        if not len(idx) or idx[0] == 0:
            return np.nan
        k = idx[0]
        return k - 1 + (v[k - 1] - 1 / np.e) / (v[k - 1] - v[k])

    return cross(ac[0] / (h * np.arange(w, 0, -1))), cross(
        ac[:, 0] / (w * np.arange(h, 0, -1))
    )


def mad(v):
    return np.median(np.abs(v - np.median(v)))


def features(image):
    im = image.astype(float)
    h, w = im.shape
    x, y = length(im)
    L = np.sqrt(x * y)
    quadrants = []
    for row in np.array_split(im, 2):
        for tile in np.array_split(row, 2, axis=1):
            u, v = length(tile)
            if 2 <= u <= tile.shape[1] / 8 and 2 <= v <= tile.shape[0] / 8:
                quadrants.append(np.sqrt(u * v))
    stable = (
        len(quadrants) >= 3 and mad(np.array(quadrants)) / np.median(quadrants) <= 0.25
    )
    span = np.ptp(np.percentile(im, [5, 95]))
    reliable = bool(
        stable
        and span > 0
        and 2 <= x <= w / 8
        and 2 <= y <= h / 8
        and max(x, y) <= 2 * min(x, y)
    )
    window = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fft2(detrend(im) * window)) ** 2
    radius = np.rint(
        np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)) * min(h, w)
    ).astype(int)
    profile = np.bincount(radius.ravel(), power.ravel()) / np.maximum(
        np.bincount(radius.ravel()), 1
    )
    spectrum = profile[2 : min(h, w) // 2]
    peaks, _ = signal.find_peaks(spectrum, prominence=0.05 * spectrum.max())
    frequency = (
        (2 + peaks[spectrum[peaks].argmax()]) / min(h, w) if len(peaks) else np.nan
    )
    grad = sobel(ndi.gaussian_filter(im, 1.5))
    return dict(
        lx=x,
        ly=y,
        scale=L,
        valid_quadrants=len(quadrants),
        reliable=reliable,
        frequency=frequency,
        q=mad(im - ndi.gaussian_filter(im, 1)) / span if span else 0.0,
        edge_contrast=np.percentile(grad, 90) / span if span else 0.0,
    )


def predict(im, setting):
    from src.segmentation.marker_refinement import (
        gradient_relief,
        watershed_with_markers,
    )
    from src.segmentation.watershed_methods import marker_controlled_watershed

    sigma, h, d, area = GRID[setting]
    if h is None:
        lab, info = marker_controlled_watershed(
            im, smoothing_sigma=sigma, marker_min_distance=d, min_area=area
        )
        return lab, info["marker_count"], np.nan
    lab, points, raw = watershed_with_markers(
        gradient_relief(im, sigma), depth=h, min_distance=d
    )
    return lab, len(points), len(raw)


def calibration(frame):
    good = frame[frame.reliable]
    return dict(
        L0=float(good.scale.median()) if len(good) >= 3 else None,
        low=float(frame.q.quantile(0.25)),
        high=float(frame.q.quantile(0.75)),
    )


def choose(f, cal, axis):
    if not f["reliable"] or cal["L0"] is None:
        return "fixed"
    ratio = f["scale"] / cal["L0"]
    if axis == "sigma":
        return min(["fixed", "S1", "S2"], key=lambda k: abs(GRID[k][0] - 1.5 * ratio))
    if axis == "depth":
        if f["q"] < cal["low"]:
            return "H1"
        return "H2" if f["q"] > cal["high"] else "fixed"
    if axis == "spacing":
        return min(["fixed", "D0", "D9"], key=lambda k: abs(GRID[k][2] - 6 * ratio))
    return "fixed"


def route(f, rule, adaptive):
    if not f["reliable"] or rule["cal"]["L0"] is None:
        return rule["fallback"]
    if rule["router"] == "adaptive":
        return adaptive
    if rule["router"] == "threshold":
        return rule["A"]
    if f["density"] == rule["cut"]:
        return rule["fallback"]
    return adaptive if f["density"] < rule["cut"] else rule["A"]


def infer(im, rule):
    f = features(im)
    fixed, markers, raw = predict(im, "fixed")
    f.update(density=1e4 * markers / im.size, raw_density=1e4 * raw / im.size)
    selected = route(f, rule, choose(f, rule["cal"], rule["axis"]))
    return (fixed if selected == "fixed" else predict(im, selected)[0]), selected, f
