# -*- coding: utf-8 -*-
"""Challenge 3.10 Detector v1: self-contained wrapper around the official baseline architecture.
Protocol: detector = Detector(scan_info); p_deg, class_probs = detector.step(y, trace_row, retrace_row); finalize()
Note: this version reproduces the logic of the official BaselineDetector (used as the v6 baseline)."""
import numpy as np

# --- Rewritten from the official challenge package evaluation/baseline.py (same mathematical definitions) ---
from collections import deque
from numpy.lib.stride_tricks import sliding_window_view

N_CLASSES = 5
RADII_NM = tuple(float(round(3.0 * 1.3 ** i, 2)) for i in range(12))
_LOG_RADII = np.log(RADII_NM)
CONFIG = {
    "work_step_nm": 1.0, "cap_fraction": 0.6, "noise_sigmas": 5.0, "residual_floor_nm": 0.25,
    "count": 3, "window": 96, "quantile": 0.25, "reference_quantile": 0.9,
    "score_at_half": 0.5252, "radius_gain": 1.14, "erosion_depth_nm": 12.0, "erosion_gain": 1.0,
    "class_weights": ((0.0,0.0,0.0,0.0,0.0),(0.006,0.314,0.384,0.194,0.007),
                      (0.456,-0.14,0.19,-0.223,0.076),(-0.413,-0.532,-0.209,-0.309,0.06),
                      (-0.048,0.358,-0.366,0.338,-0.143)),
}

def cap_profile(radius_nm, step_nm, fraction=0.6):
    half = max(1, int(fraction * radius_nm / step_nm))
    x = np.arange(-half, half + 1) * float(step_nm)
    return -(radius_nm - np.sqrt(np.maximum(radius_nm ** 2 - x ** 2, 0.0)))

def opening_1d(z, element):
    half = len(element) // 2; width = 2 * half + 1
    padded = np.pad(z, half, constant_values=np.inf)
    eroded = (sliding_window_view(padded, width) - element).min(axis=1)
    padded = np.pad(eroded, half, constant_values=-np.inf)
    return (sliding_window_view(padded, width) + element[::-1]).max(axis=1)

def combine_channels(row_trace, row_retrace):
    trace = np.asarray(row_trace, dtype=np.float64); retrace = np.asarray(row_retrace, dtype=np.float64)
    difference = trace - retrace; offset = np.median(difference); spread = np.median(np.abs(difference - offset))
    return np.minimum(trace, retrace + offset), 1.4826 * spread / np.sqrt(2.0)

def upsample(z, factor):
    n = z.size
    padded = np.concatenate([[2 * z[0] - z[1]], z, [2 * z[-1] - z[-2]], [3 * z[-1] - 2 * z[-2]]])
    position = np.arange((n - 1) * factor + 1) / factor
    i = np.minimum(position.astype(int), n - 2); t = position - i
    p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
    return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)

def apparent_log_radius(row_trace, row_retrace, pixel_size_nm, config=CONFIG):
    z, sigma = combine_channels(row_trace, row_retrace)
    factor = max(1, int(round(pixel_size_nm / config["work_step_nm"])))
    if factor > 1: z = upsample(z, factor)
    step = pixel_size_nm / factor
    threshold = max(config["noise_sigmas"] * sigma, config["residual_floor_nm"])
    kth = config["count"] * factor; previous = 0.0
    for i, radius in enumerate(RADII_NM):
        residual = z - opening_1d(z, cap_profile(radius, step, config["cap_fraction"]))
        level = np.partition(residual, -kth)[-kth]
        if level > threshold:
            if i == 0: return float(_LOG_RADII[0])
            part = (threshold - previous) / (level - previous)
            return float(_LOG_RADII[i - 1] + part * (_LOG_RADII[i] - _LOG_RADII[i - 1]))
        previous = max(level, 0.0)
    return float("nan")

class RiseTracker:
    def __init__(self, config=CONFIG):
        self.window = int(config["window"]); self.quantile = float(config["quantile"])
        self.reference_quantile = float(config["reference_quantile"])
        self.recent = deque(maxlen=self.window); self.short = []; self.history = []; self.reference = float("nan")
    def update(self, log_radius):
        if np.isfinite(log_radius): self.recent.append(log_radius)
        short = float(np.quantile(self.recent, self.quantile)) if len(self.recent) >= self.window // 2 else float("nan")
        self.short.append(short)
        if len(self.short) > self.window and np.isfinite(self.short[-1 - self.window]):
            self.history.append(self.short[-1 - self.window])
        if len(self.history) < self.window or not np.isfinite(short): return 0.0
        self.reference = float(np.quantile(self.history, self.reference_quantile))
        return max(short - self.reference, 0.0)

def cone_sphere_kernel(radius_nm, pixel_size_nm, depth_nm, half_angle_deg=15.0):
    angle = np.radians(half_angle_deg)
    tangent = radius_nm * np.cos(angle); cap_depth = radius_nm * (1.0 - np.sin(angle))
    if depth_nm <= cap_depth: reach = np.sqrt(depth_nm * (2.0 * radius_nm - depth_nm))
    else: reach = tangent + (depth_nm - cap_depth) * np.tan(angle)
    half = int(np.floor(reach / pixel_size_nm))
    axis = np.arange(-half, half + 1) * float(pixel_size_nm)
    r = np.hypot(axis[None, :], axis[:, None])
    cap = radius_nm - np.sqrt(radius_nm ** 2 - np.minimum(r, tangent) ** 2)
    return -(cap + np.maximum(r - tangent, 0.0) / np.tan(angle))

def erode_rows(image, radius_per_line, pixel_size_nm, depth_nm, half_angle_deg=15.0):
    image = np.asarray(image, dtype=np.float64); ny, nx = image.shape
    surface = image.copy(); radii = np.asarray(radius_per_line, dtype=np.float64); start = 0
    while start < ny:
        stop = start + 1
        while stop < ny and radii[stop] == radii[start]: stop += 1
        kernel = cone_sphere_kernel(radii[start], pixel_size_nm, depth_nm, half_angle_deg)
        half = kernel.shape[0] // 2
        for i, j in np.argwhere(kernel >= -depth_nm):
            u, v = j - half, i - half
            if u == 0 and v == 0: continue
            y_lo, y_hi = max(start, v), min(stop, ny + v); x_lo, x_hi = max(0, u), min(nx, nx + u)
            if y_lo >= y_hi or x_lo >= x_hi: continue
            target = surface[y_lo - v:y_hi - v, x_lo - u:x_hi - u]
            np.minimum(target, image[y_lo:y_hi, x_lo:x_hi] - kernel[i, j], out=target)
        start = stop
    return surface

def level_image(trace, retrace):
    rows = [combine_channels(a, b)[0] for a, b in zip(trace, retrace)]
    z = np.array(rows); steps = np.median(np.diff(z, axis=0), axis=1); z[1:] -= np.cumsum(steps)[:, None]
    x = np.linspace(-1.0, 1.0, z.shape[1]); column = np.median(z, axis=0); keep = np.ones(x.size, dtype=bool)
    for _ in range(3):
        fit = np.polyfit(x[keep], column[keep], 2); error = column - np.polyval(fit, x)
        spread = 1.4826 * np.median(np.abs(error[keep] - np.median(error[keep]))) + 1e-9
        keep = np.abs(error - np.median(error[keep])) < 3.0 * spread
        if keep.sum() < x.size // 4: keep[:] = True; break
    z -= np.polyval(np.polyfit(x[keep], column[keep], 2), x)[None, :]
    return z

def isotonic_increasing(values):
    blocks = []
    for value in values:
        blocks.append([float(value), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            mean, weight = blocks.pop()
            blocks[-1][0] = (blocks[-1][0] * blocks[-1][1] + mean * weight) / (blocks[-1][1] + weight); blocks[-1][1] += weight
    return np.concatenate([np.full(int(w), m) for m, w in blocks])

class Detector:
    """Submittable Detector equivalent to the official BaselineDetector."""
    def __init__(self, scan_info, config=None):
        self.config = dict(CONFIG, **(config or {}))
        self.pitch = float(scan_info["pixel_size_nm"]); self.r0 = float(scan_info.get("nominal_R0_nm", 2.0))
        self.alpha = float(scan_info.get("nominal_alpha_deg", 15.0))
        self.tracker = RiseTracker(self.config)
        self.trace, self.retrace = [], []; self.log_radius, self.rise = [], []
        self.trigger_line = -1; self.trigger_reference = float("nan")
    def step(self, y, row_trace, row_retrace):
        if y != len(self.rise): raise ValueError("lines must arrive in order, starting at 0")
        self.trace.append(np.array(row_trace, dtype=np.float32)); self.retrace.append(np.array(row_retrace, dtype=np.float32))
        log_radius = apparent_log_radius(row_trace, row_retrace, self.pitch, self.config)
        rise = self.tracker.update(log_radius); self.log_radius.append(log_radius); self.rise.append(rise)
        p_deg = 1.0 - 2.0 ** (-rise / self.config["score_at_half"])
        if self.trigger_line < 0 and p_deg >= 0.5:
            self.trigger_line = y; self.trigger_reference = self.tracker.reference
        return p_deg, self._class_probs(p_deg)
    def class_features(self):
        rise = np.asarray(self.rise); peak = float(rise.max()) if rise.size else 0.0
        if peak <= 0.0: return np.zeros(4)
        first_half = int(np.argmax(rise >= 0.5 * peak)); first_top = int(np.argmax(rise >= 0.9 * peak))
        recent = np.asarray(self.log_radius[-self.tracker.window:])
        return np.array([peak, rise[-1] / peak, (first_top - first_half) / self.tracker.window, float(np.mean(~np.isfinite(recent)))])
    def _class_probs(self, p_deg):
        weights = self.config["class_weights"]
        logits = np.asarray(weights, dtype=np.float64) @ np.concatenate([[1.0], self.class_features()])
        logits -= logits.max(); damaged = np.exp(logits[1:]); probs = np.empty(N_CLASSES)
        probs[0] = 1.0 - p_deg; probs[1:] = p_deg * damaged / damaged.sum()
        return probs
    def radius_per_line(self):
        n = len(self.rise); radius = np.full(n, self.r0)
        if self.trigger_line < 0: return radius
        short = np.asarray(self.tracker.short)
        apparent = np.exp(np.where(np.isfinite(short), short, self.trigger_reference))
        extra = self.config["radius_gain"] * (apparent - np.exp(self.trigger_reference))
        lag = int(round((1.0 - self.tracker.quantile) * self.tracker.window))
        extra = np.concatenate([extra[lag:], np.full(lag, extra[-1])])
        start = max(self.trigger_line - lag, 0)
        radius[start:] = self.r0 + isotonic_increasing(np.maximum(extra[start:], 0.0))
        return radius
    def finalize(self):
        radius = self.radius_per_line()
        image = level_image(np.array(self.trace), np.array(self.retrace))
        gain = self.config["erosion_gain"]; tip = self.r0 + gain * (radius - self.r0)
        tip = self.r0 * 1.25 ** np.round(np.log(tip / self.r0) / np.log(1.25))
        depth = min(self.config["erosion_depth_nm"], float(np.ptp(image)))
        surface = erode_rows(image, tip, self.pitch, depth, self.alpha) if depth > 0 else image
        return {"tip_radius_per_line": radius.astype(np.float32), "surface": surface.astype(np.float32)}
