"""A specimen as world-space image layers + the hidden truth, rendered like the SEM would.

World coordinates (metres) follow docs/COMPETITION.md at srot=rot=tilt=0:
    the specimen point shown at pixel (u, v) of a frame taken at stage (X, Y) is
    w = ((u - 512) * pixel - X, (v - 384) * pixel - Y)
so the stage position that centres world point w is (X, Y) = (-wx, -wy).

Rotation and tilt handling here is a PLAUSIBLE GUESS (scan rotation + stage rotation
rotate the view; tilt foreshortens y by cos(tilt)). The instrument owner should
verify the signs against the live sandbox and fix `view_to_world` if needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

H, W = 768, 1024
U0, V0 = 512.0, 384.0


@dataclass
class Layer:
    """One world-space image. `image` is float32 in [0, 1] (secondary-electron yield)."""

    image: np.ndarray
    pixel_m: float  # metres per layer pixel
    center: tuple[float, float] = (0.0, 0.0)  # world (x, y) of the layer's centre
    _pyramid: list[np.ndarray] = field(default_factory=list, repr=False)

    def level(self, out_pixel_m: float) -> tuple[np.ndarray, float]:
        """Coarsest pyramid level whose pixel is still <= the output pixel (anti-aliasing)."""
        if not self._pyramid:
            self._pyramid.append(self.image.astype(np.float32))
        k = 0
        while self.pixel_m * 2 ** (k + 1) <= out_pixel_m and min(self._pyramid[-1].shape) > 8:
            if k + 1 >= len(self._pyramid):
                a = self._pyramid[-1]
                h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
                self._pyramid.append(a[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)))
            k += 1
        return self._pyramid[k], self.pixel_m * 2**k

    def sample(self, wx: np.ndarray, wy: np.ndarray, out_pixel_m: float) -> np.ndarray:
        img, p = self.level(out_pixel_m)
        col = (wx - self.center[0]) / p + (img.shape[1] - 1) / 2
        row = (wy - self.center[1]) / p + (img.shape[0] - 1) / 2
        return ndimage.map_coordinates(img, [row, col], order=1, cval=np.nan, prefilter=False)


@dataclass
class Scene:
    """Layers (coarse first) + truth.

    truth: correct column settings, keys focus_offset (focus* - wd), stigX, stigY, gtX, gtY, gsX, gsY,
           apX, apY, scX, scY. targets: challenge_id -> {"x", "y" (stage m that centres it), "value" (SI)}.
    """

    name: str
    layers: list[Layer]
    truth: dict[str, float]
    targets: dict[str, dict] = field(default_factory=dict)
    background: float = 0.25
    frames: list[dict] = field(default_factory=list)  # recorded frames for exact replay (fixtures only)
    initial: dict = field(default_factory=dict)  # control values the fake session starts with

    def render_clean(self, controls: dict, shape: tuple[int, int]) -> np.ndarray:
        """Noise-free, blur-free view (values in [0, 1]) at scan resolution `shape`."""
        hs, ws = shape
        pixel = 0.127 / float(controls["mag"]) / W
        step = W / ws
        u = (np.arange(ws) + 0.5) * step - 0.5
        v = (np.arange(hs) + 0.5) * step - 0.5
        uu, vv = np.meshgrid(u, v)
        wx, wy = view_to_world(uu, vv, pixel, controls)
        out = np.full(shape, np.nan, np.float32)
        out_pixel = pixel * step
        for layer in self.layers:  # coarse -> fine, finer layers overwrite where they have data
            s = layer.sample(wx, wy, out_pixel)
            ok = ~np.isnan(s)
            out[ok] = s[ok]
        out[np.isnan(out)] = self.background
        return out


def view_to_world(u, v, pixel: float, c: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pixel (u, v) -> world (x, y) for controls c. See module docstring for the conventions."""
    dx = (u - U0) * pixel + float(c.get("bsX", 0.0))
    dy = (v - V0) * pixel + float(c.get("bsY", 0.0))
    th = float(c.get("srot", 0.0)) + float(c.get("rot", 0.0))
    if th:
        cs, sn = math.cos(th), math.sin(th)
        dx, dy = cs * dx - sn * dy, sn * dx + cs * dy
    tilt = float(c.get("tilt", 0.0))
    if tilt:
        dy = dy / max(math.cos(tilt), 0.05)
    return dx - float(c["stageX"]), dy - float(c["stageY"])


def world_to_stage(wx: float, wy: float) -> tuple[float, float]:
    """Stage position that centres world point (wx, wy) at srot=rot=tilt=0."""
    return -wx, -wy
