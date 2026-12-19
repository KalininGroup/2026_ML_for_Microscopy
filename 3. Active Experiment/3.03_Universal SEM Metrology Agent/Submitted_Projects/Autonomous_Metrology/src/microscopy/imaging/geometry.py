"""Pixel size and pixel <-> stage conversions (docs/COMPETITION.md, "Imaging geometry").

At srot = 0, rot = 0, no tilt: +stageX moves content right, +stageY moves content down, so
to centre pixel (u, v): dX = -(u - 512) * pixel, dY = -(v - 384) * pixel.
Rotated / tilted views: the instrument owner verifies the convention live (TASK.md) and
extends these functions. Until then they raise for srot != 0 rather than guess silently.
"""

from __future__ import annotations

import math

U0, V0 = 512.0, 384.0
IMAGE_W = 1024


def pixel_size(ro: dict) -> float:
    """Metres per pixel of the 1024-wide frame. Prefer readouts['pixel'], then hfw, then mag."""
    if ro.get("pixel"):
        return float(ro["pixel"])
    if ro.get("hfw"):
        return float(ro["hfw"]) / IMAGE_W
    return 0.127 / float(ro["mag"]) / IMAGE_W


def px_to_m(px: float, ro: dict) -> float:
    return float(px) * pixel_size(ro)


def _check_unrotated(ro: dict, srot: float = 0.0) -> None:
    st = ro.get("stage") or {}
    if abs(srot) > 1e-6 or abs(float(st.get("rot", 0.0) or 0.0)) > 1e-6:
        raise NotImplementedError("pixel<->stage with scan/stage rotation: not verified yet (instrument TASK.md)")


def stage_for_pixel(u: float, v: float, ro: dict, srot: float = 0.0) -> tuple[float, float]:
    """Stage (x, y) that puts image pixel (u, v) at the frame centre."""
    _check_unrotated(ro, srot)
    p = pixel_size(ro)
    st = ro.get("stage") or {}
    tilt = float(st.get("tilt", 0.0) or 0.0)
    x = float(st.get("x", 0.0)) - (u - U0) * p
    y = float(st.get("y", 0.0)) - (v - V0) * p / max(math.cos(tilt), 0.05)
    return x, y


def pixel_for_stage(x: float, y: float, ro: dict, srot: float = 0.0) -> tuple[float, float]:
    """Where the point that stage (x, y) would centre appears in the current frame."""
    _check_unrotated(ro, srot)
    p = pixel_size(ro)
    st = ro.get("stage") or {}
    tilt = float(st.get("tilt", 0.0) or 0.0)
    u = U0 - (x - float(st.get("x", 0.0))) / p
    v = V0 - (y - float(st.get("y", 0.0))) / p * max(math.cos(tilt), 0.05)
    return u, v
