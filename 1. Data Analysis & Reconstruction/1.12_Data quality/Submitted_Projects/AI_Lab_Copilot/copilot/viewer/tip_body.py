"""The tip as a solid body in 3D, and the smooth way from one estimate to the next.

    body = TipBody()
    body.aim(tip)                           # newest estimate (TipParams or TipMap); None keeps the old one
    body.advance(t)                         # video time in s: the drawing follows the newest estimate; math.inf: at rest
    rgb = body.picture(w, h)                # uint8, (h, w, 4), PX_PER_NM

Display only. The drawn shape follows the newest estimate within about SETTLE_S (critically damped), so it moves instead of jumping; every
number beside the picture belongs to the newest estimate. A second apex comes down at its measured place.

View: parallel projection, from a little below, so that a scale bar holds everywhere; it turns gently to and fro. The thin lines on the body are lines of equal
height, 2 nm apart. The pale upper part is not measured: the sample does not reach that high. It is continued with the flank of the
delivered tip, and two points are joined there to one body. The grey outline is the tip as delivered, seen the same way.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numba
import numpy as np
from scipy import ndimage

from copilot.contracts import TipMap, TipParams, render_tip

__all__ = ["TipBody", "CEILING_NM", "PX_PER_NM", "SETTLE_S"]

CEILING_NM = 26.0
PX_PER_NM = 7.2
SETTLE_S = 0.8
ELEVATION, SWING, TURN_S = math.radians(27.0), math.radians(28.0), 9.0
_STEP, _HALF = 0.5, 56.0                                  # grid of a tip, nm
_N = int(_HALF / _STEP)
_MAIN, _SECOND = np.array([0.13, 0.47, 0.88]), np.array([0.95, 0.52, 0.08])
_BRIDGE_NM = 4.0                                          # height above the measured part where two points begin to join


def _heights(tip: TipParams | TipMap, flank: float) -> tuple[np.ndarray, float]:
    """(height of the surface above the apex on the square grid, as the tip stands above the sample; height up to which it is known)."""
    if isinstance(tip, TipParams):
        return -render_tip(tip, _STEP, _N)[::-1, ::-1], math.inf
    u = np.arange(-_N, _N + 1) * _STEP / tip.pixel_size_nm
    hy, hx = (s // 2 for s in tip.kernel.shape)
    at = np.meshgrid(u + hy, u + hx, indexing="ij")
    z = -ndimage.map_coordinates(tip.kernel.astype(float), at, order=1, cval=-1000.0)[::-1, ::-1]
    known = float(tip.valid_depth_nm)
    inside = z <= known
    beyond = ndimage.distance_transform_edt(~inside) * _STEP
    z = np.where(inside, z, known + beyond / flank)
    return ndimage.gaussian_filter(z, 0.6 * tip.pixel_size_nm / _STEP), known      # the facets between the pixels of a map are no information


@numba.njit(parallel=True, cache=True, fastmath=True)
def _look(z, step, half, ceiling, steepest, cos_a, sin_a, cos_e, sin_e, cx, cy, sx, up):
    """Distance along the view to the first point of the body, as (height, x, y); height < 0: nothing."""
    out = np.full((up.size, sx.size, 3), -1.0)
    n = z.shape[0]
    far = 1.0 / math.sqrt(1.0 + steepest * steepest)
    for j in numba.prange(up.size):
        for i in range(sx.size):
            # the ray enters the slab 0 .. ceiling from below, in front
            lam = (0.0 - up[j] * cos_e) / sin_e
            end = (ceiling - up[j] * cos_e) / sin_e
            found = False
            for _ in range(400):
                if lam > end:
                    break
                depth = lam * cos_e - up[j] * sin_e
                x = cx + sx[i] * cos_a - depth * sin_a
                y = cy + sx[i] * sin_a + depth * cos_a
                h = up[j] * cos_e + lam * sin_e
                fx, fy = (x + half) / step, (y + half) / step
                if fx < 0 or fy < 0 or fx >= n - 1 or fy >= n - 1:
                    lam += 0.5
                    continue
                a, b = int(fx), int(fy)
                u, v = fx - a, fy - b
                s = (1 - v) * ((1 - u) * z[b, a] + u * z[b, a + 1]) + v * ((1 - u) * z[b + 1, a] + u * z[b + 1, a + 1])
                gap = (s - h) * far
                if gap < 0.02:
                    found = True
                    break
                lam += max(gap, 0.02)
            if not found:
                continue
            out[j, i, 0] = max(h, 0.0)
            out[j, i, 1] = x
            out[j, i, 2] = y
    return out


class TipBody:
    def __init__(self):
        self._to = self._now = self._speed = None         # {"main", "second", "two", "known", "cx", "cy"}
        self._t, self._shown, self._angle, self._base = None, None, 0.0, 0.0
        self._flank = math.tan(math.radians(15.0))
        self.nominal = None
        self._still = self._ghost = None
        self._at_rest = False
        self.main = None                                  # colour of the main body (RGB 0 to 1); None: blue
        self.fine = 2                                     # rays per pixel side; 1 is four times faster, for a window beside a running scan

    @property
    def ready(self) -> bool:
        return self._to is not None

    def aim(self, tip: TipParams | TipMap | None, nominal: TipParams | None = None, reach_nm: float | None = None) -> None:
        """reach_nm: how far up the tip the sample is known to reach, for an estimate that does not say it itself (two points)."""
        if nominal is not None and nominal != self.nominal:
            self.nominal, self._ghost = nominal, None
            self._flank = math.tan(math.radians(nominal.half_angle_deg))
        if tip is None or tip is self._shown or not isinstance(tip, TipMap) and tip == self._shown:
            return
        self._shown, self._still = tip, None
        second = next((b for b in getattr(tip, "lobes", ()) if b.kind == "apex"), None)
        old = self._to
        away = CEILING_NM + 10.0                          # a second point that is not there (yet) is above the ceiling
        if second is None:
            z, known = _heights(tip, self._flank)
            new = {"main": z, "second": np.full_like(z, away) if old is None else old["second"] + away * old["two"], "known": min(known, CEILING_NM), "two": 0.0,
                   "cx": 0.0, "cy": 0.0}
            if isinstance(tip, TipMap):                   # a lopsided body is not centred on its lowest point
                low = z <= 0.8 * new["known"]
                new["cy"], new["cx"] = (float(np.nonzero(low)[k].mean() - _N) * _STEP for k in (0, 1))
        else:
            place = -np.array([second.du_nm, second.dv_nm])
            z, _ = _heights(replace(tip, lobes=tuple(b for b in tip.lobes if b.kind != "apex")), self._flank)
            one = _heights(replace(tip, radius_nm=second.radius_a_nm, plateau_radius_nm=0.0, lobes=()), self._flank)[0]
            other = ndimage.shift(one, (place[1] / _STEP, place[0] / _STEP), order=1, mode="nearest") + second.recess_nm
            known = min(reach_nm or CEILING_NM, CEILING_NM)
            new = {"main": z, "second": other, "known": known, "two": 1.0, "cx": place[0] / 2, "cy": place[1] / 2}
            angle = math.atan2(place[1], place[0])
            self._place = place
            self._base = (angle + math.pi / 2) % math.pi - math.pi / 2          # both points side by side in the middle of the swing
            if self._now is not None and old["two"] == 0.0:
                self._now["second"] = other + away
                self._speed["second"] = np.zeros_like(other)
        self._to = new
        if self._now is None:
            self._rest()

    def _rest(self) -> None:
        self._now = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in self._to.items()}
        self._speed = {k: np.zeros_like(v) if isinstance(v, np.ndarray) else 0.0 for k, v in self._to.items()}

    def advance(self, t: float) -> None:
        """t: any clock that runs in video seconds; math.inf: straight to the newest estimate, in the middle of the swing."""
        if not math.isfinite(t) and self._still is not None and self._at_rest:
            return
        self._still, self._at_rest = None, not math.isfinite(t)
        if self._at_rest:
            self._rest()
            self._angle = self._base
            return
        dt = 0.0 if self._t is None else min(max(t - self._t, 0.0), 0.2)
        self._t, w = t, 5.5 / SETTLE_S
        fall = math.exp(-w * dt)
        for k, goal in self._to.items():
            off = self._now[k] - goal
            pull = (self._speed[k] + w * off) * dt
            self._speed[k] = (self._speed[k] - w * pull) * fall
            self._now[k] = goal + (off + pull) * fall
        turn = self._base + SWING * math.sin(2 * math.pi * t / TURN_S)
        self._angle += (turn - self._angle) * (1 - math.exp(-4 * dt)) if dt else 0.0

    @property
    def two(self) -> float:
        return self._now["two"]

    def _view(self, z, w, h, fine, cx, cy, low):
        sx = (np.arange(w * fine) + 0.5 - w * fine / 2) / (PX_PER_NM * fine)
        up = (np.arange(h * fine)[::-1] + 0.5) / (PX_PER_NM * fine) - MARGIN_NM + low
        return _look(z, _STEP, _HALF, CEILING_NM, 1.05 / self._flank, math.cos(self._angle), math.sin(self._angle), math.cos(ELEVATION),
                     math.sin(ELEVATION), float(cx), float(cy), sx, up)

    def picture(self, w: int, h: int) -> np.ndarray:
        if self._still is not None and self._still.shape == (h, w, 4):
            return self._still
        now, fine = self._now, self.fine
        z = now["main"]
        warm = np.zeros_like(z)
        if now["two"] > 0.01:
            low = now["known"] + _BRIDGE_NM               # above what is measured the two points grow together
            x, y = np.meshgrid(np.arange(-_N, _N + 1) * _STEP, np.arange(-_N, _N + 1) * _STEP)
            px, py = self._place
            along = np.clip((x * px + y * py) / (px * px + py * py), 0, 1)
            web = low + (np.sqrt((x - along * px) ** 2 + (y - along * py) ** 2 + 9.0) - 3.0) / 1.2 + (1 - now["two"]) * CEILING_NM
            warm = np.clip(0.5 + ((x * px + y * py) / (px * px + py * py) - 0.5) / 0.15, 0, 1)
            z = np.minimum(z, now["second"])
            k = 2.0                                       # nm, rounds the joint
            mix = np.clip(0.5 + 0.5 * (z - web) / k, 0, 1)
            z = z * (1 - mix) + web * mix - k * mix * (1 - mix)
        ca, sa, ce, se = math.cos(self._angle), math.sin(self._angle), math.cos(ELEVATION), math.sin(ELEVATION)
        grid = np.arange(-_N, _N + 1, 2) * _STEP          # lowest point on the screen, so that the body always stands on the same line
        gx, gy = np.meshgrid(grid - now["cx"], grid - now["cy"])
        low = float((z[::2, ::2] * ce - (gy * ca - gx * sa) * se)[z[::2, ::2] <= CEILING_NM].min())
        hit = self._view(z, w, h, fine, now["cx"], now["cy"], low)
        gy, gx = (ndimage.gaussian_filter(g, 1.2) for g in np.gradient(z, _STEP))
        body = hit[..., 0] >= 0
        at = [(hit[..., 2] + _HALF) / _STEP, (hit[..., 1] + _HALF) / _STEP]
        nx, ny = (np.where(body, ndimage.map_coordinates(g, at, order=1, mode="nearest"), 0.0) for g in (gx, gy))
        size = np.sqrt(nx * nx + ny * ny + 1)
        right, back, high = (nx * ca + ny * sa) / size, (-nx * sa + ny * ca) / size, -1.0 / size        # normal: across, away from the viewer, up
        facing = np.clip(-(back * ce + high * se), 0, 1)
        screen_up = -back * se + high * ce
        light = np.clip(-0.50 * right + 0.10 * screen_up - 0.35 * high + 0.72 * facing, 0, 1)
        height = hit[..., 0]
        slope = np.maximum(np.abs(np.gradient(height, axis=0)), np.abs(np.gradient(height, axis=1)))
        ring = np.abs((height / 2.0 + 0.5) % 1.0 - 0.5) * 2.0
        rings = np.clip(1.3 - ring / np.maximum(slope, 1e-4), 0, 1) * (slope < 0.6)
        part = np.where(body, ndimage.map_coordinates(warm, at, order=1, mode="nearest"), 0.0)[..., None]
        rgb = (1 - part) * (_MAIN if self.main is None else self.main) + part * _SECOND
        rgb = rgb * (0.30 + 0.66 * light)[..., None] + (0.30 * light ** 14)[..., None]
        rgb = rgb * (0.80 + 0.20 * facing)[..., None] * (1 - 0.20 * rings)[..., None]
        pale = np.clip((height - now["known"]) / 1.5, 0, 1)[..., None]
        grey = 0.80 + 0.17 * light[..., None]
        rgb = np.clip(rgb * (1 - 0.72 * pale) + grey * 0.72 * pale, 0, 1)
        out = np.zeros((*body.shape, 4))
        out[body, :3], out[body, 3] = rgb[body], 1.0
        if self.nominal is not None:                      # outline of the delivered tip, over everything
            if self._ghost is None:
                self._ghost = _heights(self.nominal, self._flank)[0]
            mask = self._view(self._ghost, w, h, fine, now["cx"], now["cy"], low)[..., 0] >= 0
            mask = ndimage.binary_fill_holes(mask)
            edge = mask & ~ndimage.binary_erosion(mask, iterations=3)
            alone = mask & ~body
            out[alone] = (0.62, 0.64, 0.67, 0.28)
            tone = np.where(body[edge][:, None], 1.0, 0.45)
            out[edge, :3] = out[edge, :3] * np.where(body[edge][:, None], 0.35, 0.0) + tone * np.where(body[edge][:, None], 0.65, 1.0)
            out[edge, 3] = np.maximum(out[edge, 3], 0.8)
        out[..., :3] *= out[..., 3:]                      # average of 2 x 2 with alpha, for smooth edges
        out = out.reshape(h, fine, w, fine, 4).mean(axis=(1, 3))
        out[..., :3] /= np.maximum(out[..., 3:], 1e-6)
        self._still = (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
        return self._still


MARGIN_NM = 2.5                                           # free space below the lowest point
