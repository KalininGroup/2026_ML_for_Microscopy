"""Draft photonic geometry files: cladding windows, nitride block and couplers, grating, heater, buried spiral.

    PYTHONPATH=src uv run python scripts/fit_photonic.py runs/sam/train/photonic/2 segmentation/geometry/photonic-2.json

Windows, block and couplers are in the same place on every seed (measured: within 0.1 um). The grating length, heater and
spiral differ and are measured here. Grating and spiral are labelled as whole areas, not single teeth or turns. The
spiral is buried and only labelled at 10 kV and above, where it can be seen on every seed. Check by eye.
"""

from __future__ import annotations

import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
from fit_soimems import View
from scipy.ndimage import binary_dilation, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.optimize import minimize

from microscopy.segment.geometry import paint

# top and bottom of the heater meander (outer edges), read off profiles of the 240 um and wide images
HEATER_Y = {1: (-162.2, 14.1), 2: (-168.3, 26.3), 3: (-173.9, 20.1), 4: (-153.5, 3.7), 6: (-163.1, 20.8), 7: (-170.0, 29.8)}
# first radius, step, turns, read by eye where the search fails because heater lines run along a turn
SPIRAL_START = {6: (70.0, 3.47, 6)}
SPIRAL_HV = 10000  # V. Buried under oxide: clear at 15 kV, but at 7 kV faint on some seeds and invisible on others
LEAD = 6.4  # um, width of the thick supply lines


def grating_end(v: View) -> float:
    """Distance from the stage centre at which the teeth stop (they start at 520 um)."""
    e = gaussian_filter1d(np.abs(np.diff(v.a[v.row(-5) : v.row(5)].mean(0))), 6)
    x = np.abs((np.arange(len(e)) + 1 - 512) * v.px + v.cx)
    return float(x[e > 0.5 * np.percentile(e, 97)].min())


def half_width(v: View, x: float) -> float:
    d = np.diff(gaussian_filter1d(v.a[:, v.col(x - 1.5) : v.col(x + 1.5) + 1].mean(1), 1.0))
    y = (np.arange(len(d)) + 1 - 384) * v.px + v.cy
    up, dn = np.where((y < 0) & (y > -12), d, -1), np.where((y > 0) & (y < 12), -d, -1)
    return float(y[dn.argmax()] - y[up.argmax()]) / 2


def legs(v: View) -> list[tuple[float, float]]:
    q = gaussian_filter(v.a, 1)[v.row(-120) : v.row(-40)].mean(0)
    e = np.flatnonzero(np.diff(np.r_[0, (q > 0.5 * (np.percentile(q, 99) + np.median(q))).astype(int), 0]))
    return [(float((i - 512) * v.px + v.cx), float((j - 512) * v.px + v.cx)) for i, j in zip(e[::2], e[1::2], strict=True)]


class Spiral:
    """Brightness along the turns of a double spiral q = (centre x, centre y, first radius, step per half turn)."""

    def __init__(self, v: View, metal: np.ndarray):
        self.v, self.im = v, np.where(metal, np.nan, gaussian_filter(v.a, 1))
        self.th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        self.th = self.th[np.abs(np.sin(self.th)) < 0.85]  # at the top and bottom the heater bends run along the turns

    def line(self, q, k) -> float:
        v, r = self.v, q[2] + q[3] * (k + (self.th % np.pi) / np.pi)
        p = [(q[1] + r * np.sin(self.th) - v.cy) / v.px + 384, (q[0] + r * np.cos(self.th) - v.cx) / v.px + 512]
        got = map_coordinates(self.im, p, order=0, cval=np.nan)
        return float(np.nanmean(got)) if np.isfinite(got).any() else 0.0

    def contrast(self, q, k) -> float:
        return self.line(q, k) - (self.line(q, k - 0.5) + self.line(q, k + 0.5)) / 2

    def score(self, q, n: int) -> float:
        c = [self.contrast(q, k) for k in range(n)]
        return -float(np.mean(c) + min(c))  # every turn must be on a line, not just some


def metal_mask(v: View) -> np.ndarray:
    a = gaussian_filter(v.a, 1)
    return binary_dilation(a > np.median(a) + 0.6 * (np.percentile(a, 99) - np.median(a)), iterations=5)


def fit_spiral(v: View, yc: float, start: tuple | None) -> tuple[np.ndarray, int, np.ndarray]:
    """Parameters q, number of turns, and contrast of each turn (1 = typical) from one before the first to one after.

    Seen on every seed: the spiral shares its centre with the heater (10, yc), and the first turn starts at 60, 70 or 80 um.
    """
    sp = Spiral(v, metal_mask(v))

    def refine(q, n):
        simplex = [q, *(np.array(q) + d for d in np.diag([0.3, 0.3, 0.3, 0.05]))]
        return minimize(sp.score, q, args=(n,), method="Nelder-Mead", options={"initial_simplex": simplex, "maxiter": 400}).x

    found = []
    if start:
        r, step, n = start
        found.append((1.0, n, refine((10.0, yc, r, step), n)))
    for r in () if start else (60, 70, 80):
        starts = [(10.0, yc + dy, r + dr, st) for dy in (-0.6, 0, 0.6) for dr in (-0.6, -0.2, 0.2) for st in np.arange(2.4, 5.0, 0.03)]
        for q in sorted(starts, key=lambda q: sp.score(q, 4))[:5]:
            q = refine(q, 4)
            ref = np.median([sp.contrast(q, k) for k in range(4)])
            n = next(k for k in range(1, 15) if sp.contrast(q, k) < 0.4 * ref)
            q = refine(q, n)
            if sp.contrast(q, -1) > 0.4 * ref:
                continue  # starts one turn too late
            found.append((-sp.score(q, n) * n, n, q))  # the most turns explained wins, unless one of them is empty
    _, n, best = max(found, key=lambda f: f[0])
    ref = np.median([sp.contrast(best, k) for k in range(n)])
    return best, n, np.array([sp.contrast(best, k) / ref for k in range(-1, n + 2)])


def picture_shift(v: View, shapes: list[dict], use_y: bool) -> tuple[float, float]:
    """How far (um) the picture has moved against the geometry: best match of heater outlines and brightness edges."""
    x, y = np.meshgrid((np.arange(1024) - 511.5) * v.px + v.cx, (np.arange(768) - 383.5) * v.px + v.cy)
    mask = paint({"classes": {"heater": 1}, "shapes": [s for s in shapes if s["class"] == "heater"]}, x, y).astype(int)
    a = gaussian_filter(np.minimum(v.a, np.percentile(v.a, 99)), 1)
    out, n = [0.0, 0.0], round(5 / v.px)
    for axis in (1, 0) if use_y else (1,):
        g, e = np.abs(np.diff(a, axis=axis)), np.diff(mask, axis=axis) != 0
        g[:120], e[:120] = 0, False  # rows that may still show the previous settings
        k = np.argmax(gaussian_filter1d([(np.roll(e, k, axis) * g).sum() for k in range(-n, n + 1)], 0.7)) - n
        out[1 - axis] = float(k * v.px)
    return out[0], out[1]


def main() -> int:
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    seed = int(d.name)
    shapes: list[dict] = []
    r = lambda *v: [round(float(a), 2) for a in v]
    for side, s in (("left", -1), ("right", 1)):
        v = View(d, f"coupler_{side}_2500V_etd")
        end, slope = grating_end(v), (half_width(v, s * 450) - half_width(v, s * 425)) / 25
        tip = 425 - (half_width(v, s * 425) - 0.5) / slope  # where the taper has become a 1 um wide waveguide
        shapes.append({"class": "cladding_window", "what": f"{side} coupler", "x": sorted((s * 330, s * 530)), "y": [-21.9, 21.9]})
        pts = [(s * end, -7), (s * tip, -0.5), (s * tip, 0.5), (s * end, 7)]
        shapes.append({"class": "nitride", "what": f"{side} taper", "kind": "polygon", "points": [r(*p) for p in pts]})
        shapes.append({"class": "grating", "what": side, "x": r(*sorted((s * end, s * 519.9))), "y": [-7.0, 7.0]})
    shapes.append({"class": "cladding_window", "what": "block", "x": [190.1, 309.9], "y": [-430.0, -370.0]})
    shapes.append({"class": "nitride", "what": "block", "x": [230.1, 269.9], "y": [-411.9, -388.1]})
    v = View(d, "heater_spiral_15000V_bse")
    q, n, c = fit_spiral(v, sum(HEATER_Y[seed]) / 2, SPIRAL_START.get(seed))
    top, bottom = HEATER_Y[seed]
    x = legs(v)
    w = float(np.median([b - a for a, b in x[:-1]]))
    low = (LEAD - w) / 2  # the last bend is as thick as the supply line, around the same centre line
    for k, (a, b) in enumerate(x):
        shapes.append({"class": "heater", "what": f"leg {k}", "x": r(a, b), "y": r(*((-480, bottom + low) if k == len(x) - 1 else (top, bottom)))})
    for k, ((a, _), (_, b)) in enumerate(pairwise(x)):
        last = k == len(x) - 2
        y = (bottom - w - low * last, bottom + low * last) if k % 2 == 0 else (top, top + w)
        shapes.append({"class": "heater", "what": "bend", "x": r(a, b), "y": r(*y)})
    mid = (x[0][0] + x[0][1]) / 2
    shapes.append({"class": "heater", "what": "lead", "x": r(mid - LEAD / 2, mid + LEAD / 2), "y": r(-480, top + w)})
    # Changing the beam voltage moves the picture; the geometry is measured at 15 kV. Up and down only shows where a bend is in view.
    use_y = top > v.cy - 384 * v.px + 120 * v.px or bottom < v.cy + 380 * v.px
    shifts, seen = {}, {}
    for name in ("20000V_bse", "15000V_bse", "7000V_bse", "5000V_etd"):
        w2 = View(d, f"heater_spiral_{name}")
        dx, dy = picture_shift(w2, shapes, use_y) if name != "15000V_bse" else (0.0, 0.0)
        shifts[f"heater_spiral_{name}"] = r(dx, dy)
        w2.cx, w2.cy = w2.cx - dx, w2.cy - dy
        sp = Spiral(w2, metal_mask(w2))
        noise = np.nanstd(sp.im) / np.sqrt(150)  # spread of an average over the roughly 150 separate spots of a turn
        seen[name] = float(np.mean([sp.contrast(q, k) for k in range(n)]) / noise)
    shapes.insert(0, {"class": "spiral", "kind": "double_spiral", "centre": r(q[0], q[1]), "r_in": round(q[2] - 0.6, 2),
                      "r_out": round(q[2] + (n - 1) * q[3] + 0.6, 2), "step": round(float(q[3]), 3), "min_hv": SPIRAL_HV})
    head = {"specimen": "photonic", "seed": seed, "note": "Drafted by scripts/fit_photonic.py. World micrometres. Grating and spiral "
            "are whole areas. Not labelled: the second heater and the ring window (no training views there).",
            "classes": {"background": 0, "cladding_window": 1, "nitride": 2, "grating": 3, "heater": 4, "spiral": 5}, "shifts": shifts}
    text = json.dumps(head)[:-1] + ', "shapes": [\n ' + ",\n ".join(map(json.dumps, shapes)) + "\n]}\n"
    json.loads(text)
    out.write_text(text)
    print(f"seed {seed}: grating to {end:.1f}, {len(x)} legs {w:.1f} um wide, spiral centre {r(q[0], q[1])} first radius {q[2]:.1f} "
          f"step {q[3]:.2f}, {n} lines, contrast from one before to one after: {c.round(2)}; visibility "
          + ", ".join(f"{k} {a:.1f}" for k, a in seen.items()) + f"; shifts {list(shifts.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
