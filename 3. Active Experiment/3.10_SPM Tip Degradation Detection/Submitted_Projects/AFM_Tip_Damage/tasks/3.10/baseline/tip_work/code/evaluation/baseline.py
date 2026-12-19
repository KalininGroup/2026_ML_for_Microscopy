"""Causal streaming baseline for Challenge 3.10. All lengths are in nm.

Detection. Each incoming line is reduced to one number, the apparent apex
radius: the smallest spherical cap that no longer fits under every convex
feature of that line (a one-dimensional, cap-only form of the certainty test
behind blind tip estimation). A sharp tip leaves sharp tops on sharp sample
features; after blunting, fracture or debris pickup no line can show a top
sharper than the new apex. The detector tracks a low quantile of the apparent
radius over the most recent lines and reports how far it has risen above the
same statistic earlier in this scan. It never looks at another scan, at a
later line, or at any label.

Reconstruction (after the last line). The effective radius is the nominal
radius plus the calibrated rise of the apparent radius, made non-decreasing.
The surface is the levelled image eroded by the estimated cone-sphere tip of
each line (Villarrubia surface reconstruction with one tip per line).

Known limits, stated so nobody mistakes this for a strong model: a second
apex as sharp as the first barely changes the apparent radius, so double tips
are mostly missed; smooth scenes (bacteria) certify no radius at all; a scene
whose own features turn blunter down the image looks like a blunting tip.
The constants below were fitted on the training split only (see
agents/eval-1/checks/fit_baseline.py) and are not calibrated to any
instrument.
"""

from collections import deque

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

N_CLASSES = 5

# Candidate cap radii, a geometric ladder from 3 nm to about 54 nm.
RADII_NM = tuple(float(round(3.0 * 1.3 ** i, 2)) for i in range(12))
_LOG_RADII = np.log(RADII_NM)

CONFIG = {
    "work_step_nm": 1.0,        # coarser lines are resampled to about this pitch
    "cap_fraction": 0.6,        # cap half-width as a fraction of its radius
    "noise_sigmas": 5.0,        # residual threshold in units of line noise
    "residual_floor_nm": 0.25,  # and its floor
    "count": 3,                 # samples (at native pitch) that must exceed it
    "window": 96,               # lines in the short-term estimate
    "quantile": 0.25,           # low quantile taken over that window
    "reference_quantile": 0.9,  # quantile of the lagged history used as reference
    "score_at_half": 0.5252,     # log-radius rise mapped to p = 0.5 (train fit)
    "radius_gain": 1.14,        # nm of tip radius per nm of apparent rise (train fit)
    "erosion_depth_nm": 12.0,   # deepest part of the tip used for deconvolution
    "erosion_gain": 1.0,        # share of the estimated rise used for deconvolution
    # (5, 5): logits of classes 0-4 = W @ [1, class_features()]; row 0 is unused
    # because p(clean) is 1 - p_deg. None gives an even split over classes 1-4.
    "class_weights": ((0.0, 0.0, 0.0, 0.0, 0.0),
                      (0.006, 0.314, 0.384, 0.194, 0.007),
                      (0.456, -0.14, 0.19, -0.223, 0.076),
                      (-0.413, -0.532, -0.209, -0.309, 0.06),
                      (-0.048, 0.358, -0.366, 0.338, -0.143)),
}


def cap_profile(radius_nm, step_nm, fraction=0.6):
    """Heights (<= 0) of a spherical cap sampled every step_nm about its apex."""
    half = max(1, int(fraction * radius_nm / step_nm))
    x = np.arange(-half, half + 1) * float(step_nm)
    return -(radius_nm - np.sqrt(np.maximum(radius_nm ** 2 - x ** 2, 0.0)))


def opening_1d(z, element):
    """Grey opening of a line by a symmetric element; the line continues at
    +inf beyond both ends, so the ends themselves never produce a residual."""
    half = len(element) // 2
    width = 2 * half + 1
    padded = np.pad(z, half, constant_values=np.inf)
    eroded = (sliding_window_view(padded, width) - element).min(axis=1)
    padded = np.pad(eroded, half, constant_values=-np.inf)
    return (sliding_window_view(padded, width) + element[::-1]).max(axis=1)


def combine_channels(row_trace, row_retrace):
    """Return (line, sigma). The line is the pointwise minimum of trace and
    offset-aligned retrace, which drops the parachuting tail of whichever
    direction was descending. sigma is the per-sample noise estimated from
    the trace-retrace difference."""
    trace = np.asarray(row_trace, dtype=np.float64)
    retrace = np.asarray(row_retrace, dtype=np.float64)
    difference = trace - retrace
    offset = np.median(difference)
    spread = np.median(np.abs(difference - offset))
    return np.minimum(trace, retrace + offset), 1.4826 * spread / np.sqrt(2.0)


def upsample(z, factor):
    """Catmull-Rom interpolation to `factor` samples per pixel. Straight
    segments would put a corner at every pixel of a curved flank, and a small
    cap reads each corner as a sharp top."""
    n = z.size
    padded = np.concatenate([[2 * z[0] - z[1]], z, [2 * z[-1] - z[-2]],
                             [3 * z[-1] - 2 * z[-2]]])
    position = np.arange((n - 1) * factor + 1) / factor
    i = np.minimum(position.astype(int), n - 2)
    t = position - i
    p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
    return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                  + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)


def apparent_log_radius(row_trace, row_retrace, pixel_size_nm, config=CONFIG):
    """Log of the apparent apex radius of one line, or nan if no cap up to the
    largest candidate leaves a residual (nothing sharp enough to tell)."""
    z, sigma = combine_channels(row_trace, row_retrace)
    factor = max(1, int(round(pixel_size_nm / config["work_step_nm"])))
    if factor > 1:
        z = upsample(z, factor)
    step = pixel_size_nm / factor
    threshold = max(config["noise_sigmas"] * sigma, config["residual_floor_nm"])
    kth = config["count"] * factor
    previous = 0.0
    for i, radius in enumerate(RADII_NM):
        residual = z - opening_1d(z, cap_profile(radius, step, config["cap_fraction"]))
        level = np.partition(residual, -kth)[-kth]
        if level > threshold:
            if i == 0:
                return float(_LOG_RADII[0])
            part = (threshold - previous) / (level - previous)
            return float(_LOG_RADII[i - 1] + part * (_LOG_RADII[i] - _LOG_RADII[i - 1]))
        previous = max(level, 0.0)
    return float("nan")


class RiseTracker:
    """Short-term low quantile of the apparent log radius against its own
    lagged history. update() returns the rise (>= 0) for the current line."""

    def __init__(self, config=CONFIG):
        self.window = int(config["window"])
        self.quantile = float(config["quantile"])
        self.reference_quantile = float(config["reference_quantile"])
        self.recent = deque(maxlen=self.window)
        self.short = []      # short-term estimate per line (nan until warm)
        self.history = []    # lagged short-term estimates that were finite
        self.reference = float("nan")

    def update(self, log_radius):
        if np.isfinite(log_radius):
            self.recent.append(log_radius)
        short = (float(np.quantile(self.recent, self.quantile))
                 if len(self.recent) >= self.window // 2 else float("nan"))
        self.short.append(short)
        if len(self.short) > self.window and np.isfinite(self.short[-1 - self.window]):
            self.history.append(self.short[-1 - self.window])
        if len(self.history) < self.window or not np.isfinite(short):
            return 0.0
        self.reference = float(np.quantile(self.history, self.reference_quantile))
        return max(short - self.reference, 0.0)


def cone_sphere_kernel(radius_nm, pixel_size_nm, depth_nm, half_angle_deg=15.0):
    """2D tip heights T <= 0 (apex 0) of a sphere-capped cone, on the smallest
    odd square that holds every point within depth_nm of the apex."""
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
    """Upper bound on the surface given the image and one tip radius per line:
    S(x, y) <= min over (u, v) of I(x + u, y + v) - T_{y+v}(u, v).
    Tip points deeper than depth_nm are ignored, which only loosens the bound."""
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
            # image rows start..stop-1 constrain surface rows shifted by -v
            y_lo, y_hi = max(start, v), min(stop, ny + v)
            x_lo, x_hi = max(0, u), min(nx, nx + u)
            if y_lo >= y_hi or x_lo >= x_hi:
                continue
            target = surface[y_lo - v:y_hi - v, x_lo - u:x_hi - u]
            np.minimum(target, image[y_lo:y_hi, x_lo:x_hi] - kernel[i, j], out=target)
        start = stop
    return surface


def level_image(trace, retrace):
    """Remove line offsets and a quadratic fast-axis background.

    Lines are chained by the median height change between neighbours, which
    ignores features as long as most of a line repeats the one before it.
    """
    rows = []
    for a, b in zip(trace, retrace):
        rows.append(combine_channels(a, b)[0])
    z = np.array(rows)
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
    """Least-squares non-decreasing fit (pool adjacent violators)."""
    blocks = []  # [mean, weight]
    for value in values:
        blocks.append([float(value), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            mean, weight = blocks.pop()
            blocks[-1][0] = (blocks[-1][0] * blocks[-1][1] + mean * weight) / (blocks[-1][1] + weight)
            blocks[-1][1] += weight
    return np.concatenate([np.full(int(w), m) for m, w in blocks])


class BaselineDetector:
    """Streaming detector with the harness protocol.

        detector = BaselineDetector(scan_info)
        p_deg, class_probs = detector.step(y, row_trace, row_retrace)   # y = 0, 1, ...
        outputs = detector.finalize()   # {"tip_radius_per_line", "surface"}

    scan_info needs pixel_size_nm; nominal_R0_nm and nominal_alpha_deg default
    to 2 nm and 15 degrees.
    """

    def __init__(self, scan_info, config=None):
        self.config = dict(CONFIG, **(config or {}))
        self.pitch = float(scan_info["pixel_size_nm"])
        self.r0 = float(scan_info.get("nominal_R0_nm", 2.0))
        self.alpha = float(scan_info.get("nominal_alpha_deg", 15.0))
        self.tracker = RiseTracker(self.config)
        self.trace, self.retrace = [], []
        self.log_radius, self.rise = [], []
        self.trigger_line = -1
        self.trigger_reference = float("nan")

    def step(self, y, row_trace, row_retrace):
        if y != len(self.rise):
            raise ValueError("lines must arrive in order, starting at 0")
        self.trace.append(np.array(row_trace, dtype=np.float32))
        self.retrace.append(np.array(row_retrace, dtype=np.float32))
        log_radius = apparent_log_radius(row_trace, row_retrace, self.pitch, self.config)
        rise = self.tracker.update(log_radius)
        self.log_radius.append(log_radius)
        self.rise.append(rise)
        p_deg = 1.0 - 2.0 ** (-rise / self.config["score_at_half"])
        if self.trigger_line < 0 and p_deg >= 0.5:
            self.trigger_line = y
            self.trigger_reference = self.tracker.reference
        return p_deg, self._class_probs(p_deg)

    # -- classification ----------------------------------------------------
    def class_features(self):
        """Four numbers describing the rise seen so far (all causal).

        peak rise; rise now relative to the peak; lines from half the peak to
        90 % of it, in windows; fraction of recent lines with no sharp top.
        """
        rise = np.asarray(self.rise)
        peak = float(rise.max()) if rise.size else 0.0
        if peak <= 0.0:
            return np.zeros(4)
        first_half = int(np.argmax(rise >= 0.5 * peak))
        first_top = int(np.argmax(rise >= 0.9 * peak))
        recent = np.asarray(self.log_radius[-self.tracker.window:])
        return np.array([peak, rise[-1] / peak,
                         (first_top - first_half) / self.tracker.window,
                         float(np.mean(~np.isfinite(recent)))])

    def _class_probs(self, p_deg):
        weights = self.config["class_weights"]
        if weights is None:
            # Without fitted weights: clean versus an even split of the rest.
            probs = np.full(N_CLASSES, p_deg / (N_CLASSES - 1))
            probs[0] = 1.0 - p_deg
            return probs
        logits = np.asarray(weights, dtype=np.float64) @ np.concatenate(
            [[1.0], self.class_features()])
        logits -= logits.max()
        damaged = np.exp(logits[1:])
        probs = np.empty(N_CLASSES)
        probs[0] = 1.0 - p_deg
        probs[1:] = p_deg * damaged / damaged.sum()
        return probs

    # -- reconstruction ----------------------------------------------------
    def radius_per_line(self):
        """Effective radius per line from the whole scan (not causal)."""
        n = len(self.rise)
        radius = np.full(n, self.r0)
        if self.trigger_line < 0:
            return radius
        short = np.asarray(self.tracker.short)
        apparent = np.exp(np.where(np.isfinite(short), short, self.trigger_reference))
        extra = self.config["radius_gain"] * (apparent - np.exp(self.trigger_reference))
        # The short-term quantile answers a step after about (1 - q) windows.
        lag = int(round((1.0 - self.tracker.quantile) * self.tracker.window))
        extra = np.concatenate([extra[lag:], np.full(lag, extra[-1])])
        start = max(self.trigger_line - lag, 0)
        radius[start:] = self.r0 + isotonic_increasing(np.maximum(extra[start:], 0.0))
        return radius

    def finalize(self):
        radius = self.radius_per_line()
        image = level_image(np.array(self.trace), np.array(self.retrace))
        gain = self.config["erosion_gain"]
        tip = self.r0 + gain * (radius - self.r0)
        # A few distinct radii keep the erosion to a few kernels.
        tip = self.r0 * 1.25 ** np.round(np.log(tip / self.r0) / np.log(1.25))
        depth = min(self.config["erosion_depth_nm"], float(np.ptp(image)))
        surface = erode_rows(image, tip, self.pitch, depth, self.alpha) if depth > 0 else image
        return {"tip_radius_per_line": radius.astype(np.float32),
                "surface": surface.astype(np.float32)}
