"""Kikuchi enhancement without AI.

1. Flatten: log intensity minus its azimuthal median and minus a wide blur.
2. Average ALONG the local line direction. Long thin filters at many angles vote for the
   direction; strong signal gets a short filter (sharp), weak signal a long one (smooth).
3. Fade regions where nothing stands above the measured noise to plain grey.
4. Set contrast and grey tones.
Every output pixel is computed from measured pixels near it. Nothing is drawn or completed.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .preprocessing import blur, clean, estimate_noise, find_beam_center, radial_median


@dataclass
class Look:
    smoothing: float = 1.0        # length of the line filter
    noise_cut: float = 1.0        # how clearly a region must stand above the noise
    background: float = 12.0      # px, larger keeps broader shading
    evenness: float = 0.35        # 0 = true contrast, 1 = weak and strong bands equally visible
    contrast: float = 1.0
    grey: int = 72                # tone of empty areas
    vignette: float = 0.35        # darkening towards the edges


ANGLES = {4.0: 24, 10.0: 36, 22.0: 60}        # a short filter is broad in angle and needs fewer directions


@lru_cache(maxsize=12)
def _kernels(sa: float, sc: float, n: int) -> list:
    return [_line_kernel(sa, sc, 180.0 * i / n) for i in range(n)]


def _line_kernel(sa: float, sc: float, deg: float) -> np.ndarray:
    """Anisotropic Gaussian: sigma sa along the line, sc across."""
    h = int(math.ceil(2.6 * sa))
    y, x = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    u, v = x * c + y * s, -x * s + y * c
    k = np.exp(-0.5 * ((u / sa) ** 2 + (v / sc) ** 2))
    return k / k.sum()


def _smooth01(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


class Prepared:
    """Slow part, independent of the tone settings."""

    def __init__(self, data: np.ndarray, footer: int = 0, background: float = 12.0, smoothing: float = 1.0, center=None):
        a = clean(data)
        # keep the burned-in scale bar for the finished picture
        ink = a[a.shape[0] - footer:] if footer else None
        self.footer = None if ink is None else (np.clip(ink / max(float(a.max()), 1e-9), 0, 1) * 255).astype(np.uint8)
        # all filter sizes are tuned for 512-pixel frames: reduce larger ones first
        self.scale = 1.0
        if max(a.shape) > 768:
            s = 512 / max(a.shape)
            size = (round(a.shape[1] * s), round(a.shape[0] * s))
            self.scale = size[0] / a.shape[1]
            a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
            footer = math.ceil(footer * self.scale)
        self.shape = a.shape                                             # working size
        h = a.shape[0] - footer
        a = a[:h]
        valid = np.ones(a.shape, bool)
        a = a - float(np.percentile(a, 0.5))
        med = cv2.medianBlur(a, 3)
        gain, b = estimate_noise(a, valid)
        sd = np.sqrt(np.clip(gain * np.clip(med, 0, None) + b, 1e-9, None))
        a = np.where(np.abs(a - med) > 6 * sd, med, a)                # X-ray hits
        self.center = find_beam_center(a, valid) if center is None else (np.asarray(center, float) + 0.5) * self.scale - 0.5      # center: original pixels
        s = blur(np.clip(a, 0, None), 1.0)
        c = max(float(np.percentile(s, 60)), 1e-6)
        g = np.log(s + c)
        prof, self.r = radial_median(g, valid, self.center)
        g = g - np.interp(self.r, np.arange(len(prof)), gaussian_filter1d(prof, 0.7)).astype(np.float32)
        g = (g - blur(g, background)).astype(np.float32)
        # expected noise of g at this brightness
        level = blur(s, 2.0)
        self.f = (np.sqrt(gain * level + b) / (level + c)).astype(np.float32)
        self.dim = self.r > np.percentile(self.r, 60)                   # almost no pattern out here
        # 8-bit pictures are often cut to pure black outside, which would look noise-free:
        # measure the noise where pixel values actually vary
        alive = blur((np.abs(a - np.median(a)) > 1e-6).astype(np.float32), 3.0) > 0.5
        if (alive & self.dim).sum() < 0.5 * self.dim.sum() and alive.sum() > 2000:
            far = np.percentile(self.r[alive], 70)
            self.dim = alive & (self.r >= far)
        z = g / self.f
        z /= self._spread(z)
        self.g, self.z = g, z
        self.out, self.energy = self._filter(z, smoothing)

    def _filter(self, z, smoothing):
        snr = np.sqrt(np.clip(blur(blur(z, 0.8) ** 2, 5.0) / self._spread(blur(z, 0.8)) ** 2 - 1, 0, None))
        layers = [z] + [self._oriented(z, sa * smoothing, sc, ANGLES[sa]) for sa, sc in ((4.0, 0.7), (10.0, 1.0), (22.0, 1.5))]
        # sharp where the signal is strong, longer averages where it is weak
        w0 = _smooth01(snr, 7, 14)
        w1 = _smooth01(snr, 2.5, 6) * (1 - w0)
        w2 = _smooth01(snr, 0.9, 2.2) * (1 - w0 - w1)
        out = w0 * layers[0] + w1 * layers[1][0] + w2 * layers[2][0] + (1 - w0 - w1 - w2) * layers[3][0]
        # does this REGION contain directional signal? Judged on the medium filter.
        e = blur(layers[2][1] ** 2, 9.0)
        d = e[self.dim]
        mid = float(np.median(d))
        return out, (e - mid) / (1.4826 * float(np.median(np.abs(d - mid))) + 1e-9)

    def _spread(self, f):
        d = f[self.dim]
        return float(1.4826 * np.median(np.abs(d - np.median(d)))) + 1e-9

    def _oriented(self, z, sa, sc, n):
        """Average along the direction that the NEIGHBOURHOOD agrees on.

        The vote is smoothed over a small area, so a band and the gap beside it use the
        same direction and the band keeps its own soft edge profile.
        """
        kernels = _kernels(sa, sc, n)
        noise = self._spread(cv2.filter2D(z, cv2.CV_32F, kernels[0], borderType=cv2.BORDER_REFLECT))

        def one(k):
            r = cv2.filter2D(z, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
            v = cv2.multiply(r, r, scale=1 / noise ** 2)
            return r, blur(cv2.min(v, 400.0), 3.0 + 0.15 * sa)

        def vote(part):
            num, den = np.zeros_like(z), np.zeros_like(z)
            for r, v in part:
                # relative vote: a few neighbouring directions share the weight
                w = cv2.exp((v - top) * soft)
                num += w * r
                den += w
            return num, den

        workers = min(4, os.cpu_count() or 2)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(one, kernels))
            top = res[0][1].copy()
            for _, v in res[1:]:
                cv2.max(top, v, dst=top)
            soft = 9.0 / (top + 2.0)
            parts = list(pool.map(vote, [res[i::workers] for i in range(workers)]))
        return sum(p[0] for p in parts) / sum(p[1] for p in parts), np.sqrt(top)


def _main_region(energy: np.ndarray, threshold: float) -> np.ndarray:
    """Soft mask without isolated small islands: a Kikuchi pattern is one extended object."""
    m = (energy > threshold).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.zeros(energy.shape, np.float32)
    keep = np.zeros(n, np.uint8)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= max(0.004 * m.size, 0.03 * st[1:, cv2.CC_STAT_AREA].max())
    core = cv2.dilate(keep[lab], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return np.clip(blur(core.astype(np.float32), 4.0), 0, 1)


def render(p: Prepared, look: Look, size: int = 1024) -> np.ndarray:
    """8-bit picture; the longer side has `size` pixels, the full frame is kept."""
    keep = _smooth01(np.log1p(np.clip(p.energy, 0, None)), math.log1p(3.0 * look.noise_cut), math.log1p(45.0 * look.noise_cut))
    keep = keep * _main_region(p.energy, 5.0 * look.noise_cut)
    s = p.out * p.f * keep
    if look.evenness > 0:
        local = np.sqrt(blur(s * s, 16.0))
        ref = float(np.percentile(local, 95)) + 1e-9
        s = s * (ref / (local + 0.15 * ref)) ** look.evenness
    h, w = p.shape
    k = size / max(h, w)
    up = cv2.resize(s, (round(w * k), round(p.z.shape[0] * k)), interpolation=cv2.INTER_CUBIC)
    lim = np.percentile(np.abs(up), 99.0) + 1e-9
    t = up / lim * 0.9 * look.contrast
    # bright side gets most of the range, dark side fades to black
    g = np.where(t >= 0, look.grey + (245 - look.grey) * np.tanh(1.25 * t), look.grey * (1 + np.tanh(1.5 * t)))
    if look.vignette > 0:
        yy, xx = np.indices(up.shape, dtype=np.float32)
        rr = np.hypot(xx / k - p.center[0], yy / k - p.center[1]) / (0.5 * max(h, w))
        g = g * (1 - look.vignette * _smooth01(rr, 0.35, 1.25))
    out = np.zeros((round(h * k), round(w * k)), np.uint8)
    out[: g.shape[0]] = np.clip(g, 0, 255).astype(np.uint8)
    if p.footer is not None and out.shape[0] > g.shape[0]:
        out[g.shape[0]:] = cv2.resize(p.footer, (out.shape[1], out.shape[0] - g.shape[0]), interpolation=cv2.INTER_LINEAR)
    return out
