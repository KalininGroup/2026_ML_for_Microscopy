"""Class masks from a hand-checked geometry file (segmentation/geometry/<specimen>-<seed>.json).

Shapes are in world micrometres (0, 0 = stage centre, +x right, +y down at zero tilt/rotation), painted in order.
"""

from __future__ import annotations

from itertools import product

import numpy as np
from PIL import Image, ImageDraw

COLORS = [(0, 0, 0), (255, 70, 70), (60, 150, 255), (255, 200, 0), (60, 210, 110), (200, 90, 255), (0, 220, 220),
          (255, 140, 0), (150, 200, 40), (255, 120, 200), (120, 120, 255), (200, 160, 100), (0, 160, 130), (230, 230, 80),
          (170, 60, 60), (120, 200, 255), (180, 255, 180), (210, 130, 255)]


TILT_HEIGHT_UM = 84.5  # soimems top surface above the tilt axis, measured on seed 6: tilting slides the view by h*sin(tilt)


def view_matrix(srot: float, rot: float, tilt: float) -> np.ndarray:
    """2x2 world -> image matrix: stage rotation, then tilt (squashes y), then scan rotation. Measured in the sandbox."""

    def turn(t):
        return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

    return turn(srot) @ np.diag([1.0, np.cos(tilt)]) @ turn(rot)


def frame_world_um(ro: dict, shape: tuple[int, int], srot: float = 0.0, height: float = TILT_HEIGHT_UM,
                   shift: tuple[float, float] = (0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """World (x, y) in um, on the top surface, of every pixel of an image with readouts `ro` and scan rotation `srot`.

    shift: extra image shift in um (small leftover offsets, found by matching).
    """
    h, w = shape
    px = ro["pixel"] * 1e6
    st = ro["stage"]
    tilt, rot = st.get("tilt", 0.0), st.get("rot", 0.0)
    x, y = np.meshgrid((np.arange(w) - w / 2) * px, (np.arange(h) - h / 2) * px)
    slide = height * np.sin(tilt)  # the surface moves up in the unrotated view
    x, y = x - shift[0] - np.sin(srot) * slide, y - shift[1] + np.cos(srot) * slide
    inv = np.linalg.inv(view_matrix(srot, rot, tilt))
    return inv[0, 0] * x + inv[0, 1] * y - st["x"] * 1e6, inv[1, 0] * x + inv[1, 1] * y - st["y"] * 1e6


def in_polygon(points: list, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    inside = np.zeros(x.shape, bool)
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1], strict=True):
        if y0 != y1:
            inside ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return inside


def in_double_spiral(s: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ring filled by two interleaved spiral arms: both radii grow by `step` over half a turn, then start again."""
    dx, dy = x - s["centre"][0], y - s["centre"][1]
    grow = s["step"] * (np.arctan2(dy, dx) % np.pi) / np.pi
    r = np.hypot(dx, dy)
    return (r >= s["r_in"] + grow) & (r < s["r_out"] + grow)


def paint(geo: dict, wx: np.ndarray, wy: np.ndarray, hv: float | None = None) -> np.ndarray:
    """Class id (uint8) at each world position. Exact for any view: nothing is interpolated.

    A shape with `min_hv` (volts) is buried: it is left out of images taken at a lower beam voltage `hv`.
    """
    mask = np.zeros(wx.shape, np.uint8)
    for s in geo["shapes"]:
        if hv is not None and hv < s.get("min_hv", 0):
            continue
        if s.get("kind") in ("polygon", "double_spiral"):
            hit = in_polygon(s["points"], wx, wy) if s["kind"] == "polygon" else in_double_spiral(s, wx, wy)
            mask[hit] = geo["classes"][s["class"]]
            continue
        nx, dx = s.get("repeat_x", (1, 0))
        ny, dy = s.get("repeat_y", (1, 0))
        for i, j in product(range(nx), range(ny)):
            x0, x1 = (v + i * dx for v in s["x"])
            y0, y1 = (v + j * dy for v in s["y"])
            if s.get("kind") == "ellipse":
                inside = ((2 * wx - x0 - x1) / (x1 - x0)) ** 2 + ((2 * wy - y0 - y1) / (y1 - y0)) ** 2 <= 1
            else:
                inside = (wx >= x0) & (wx < x1) & (wy >= y0) & (wy < y1)
            mask[inside] = geo["classes"][s["class"]]
    return mask


def overlay(img: np.ndarray, mask: np.ndarray, classes: dict[str, int]) -> Image.Image:
    """Image with each class tinted and outlined, plus a colour key."""
    lo, hi = np.percentile(img, [0.5, 99.5])
    g = np.repeat((np.clip((img.astype(float) - lo) / max(hi - lo, 1e-9), 0, 1) * 255)[..., None], 3, axis=2)
    col = np.array(COLORS, float)[mask % len(COLORS)]
    edge = np.zeros(mask.shape, bool)
    edge[1:] |= mask[1:] != mask[:-1]
    edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    out = np.where((mask > 0)[..., None], 0.65 * g + 0.35 * col, g)
    out[edge] = (255, 255, 255)
    im = Image.fromarray(out.astype(np.uint8))
    draw = ImageDraw.Draw(im)
    named = [(n, c) for n, c in classes.items() if c]
    draw.rectangle((0, 0, 150, 14 * len(named) + 6), fill=(0, 0, 0))
    for k, (name, c) in enumerate(named):
        draw.text((6, 3 + 14 * k), name.replace("_", " "), fill=COLORS[c % len(COLORS)])
    return im
