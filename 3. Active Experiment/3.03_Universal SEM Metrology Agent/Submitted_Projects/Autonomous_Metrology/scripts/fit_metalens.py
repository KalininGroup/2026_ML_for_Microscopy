"""Draft metalens geometry files: the lens disc and the square test lattice beside it.

    PYTHONPATH=src uv run python scripts/fit_metalens.py runs/sam/train/metalens/2 segmentation/geometry/metalens-2.json

Whole areas, not single pillars: those cannot be made out at challenge zoom. Start values come from the shot list (read off
the wide images by eye). Edges are where the smoothed brightness is half way between inside and outside. Check by eye.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from fit_soimems import View
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares

STALE = 120  # top rows can still show the previous settings


def crossing(v: View, x: np.ndarray, y: np.ndarray, t: np.ndarray, img: np.ndarray) -> float | None:
    """Where along the line (x, y), parametrised by t (um, inside to outside), brightness falls half way."""
    c, r = (x - v.cx) / v.px + 512, (y - v.cy) / v.px + 384
    if c.min() < 5 or c.max() > 1018 or r.min() < STALE or r.max() > 762:
        return None
    q = map_coordinates(img, [r, c], order=1)
    n = len(q) // 4
    inside, outside = q[:n].mean(), q[-n:].mean()
    hit = np.flatnonzero((q[:-1] >= (inside + outside) / 2) & (q[1:] < (inside + outside) / 2))
    return float(t[hit[len(hit) // 2]]) if len(hit) and inside > 1.15 * outside else None


def main() -> int:
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    seed = int(d.name)
    shots = {s["name"]: s for s in json.loads(Path("segmentation/shots/metalens-train.json").read_text()) if s["seed"] == seed}
    cx, cy = shots["lens_full_2500V_etd"]["x_um"], shots["lens_full_2500V_etd"]["y_um"]
    r0 = shots["lens_edge_right_2500V_etd"]["x_um"] + 10 - cx
    pts = []
    t = np.arange(-9, 9, 0.1)
    for name in ("lens_full_2500V_etd", "lens_edge_right_2500V_etd", "lens_edge_lowerleft_2500V_etd"):
        v = View(d, name)
        img = gaussian_filter(v.a, 1.0 / v.px)
        for a in np.linspace(0, 2 * np.pi, 720, endpoint=False):
            hit = crossing(v, cx + (r0 + t) * np.cos(a), cy + (r0 + t) * np.sin(a), t, img)
            if hit is not None:
                pts.append((cx + (r0 + hit) * np.cos(a), cy + (r0 + hit) * np.sin(a)))
    p = np.array(pts)
    fit = least_squares(lambda q: np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) - q[2], (cx, cy, r0), loss="soft_l1", f_scale=0.5)
    x, y, rad = fit.x
    off = np.abs(np.hypot(p[:, 0] - x, p[:, 1] - y) - rad)
    v = View(d, "lattice_2500V_etd")
    img = gaussian_filter(v.a, 1.0 / v.px)
    lx, ly = shots["lattice_2500V_etd"]["x_um"], shots["lattice_2500V_etd"]["y_um"]
    sides = []
    s = np.arange(-6, 6, 0.1)
    for ux, uy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        got = [crossing(v, lx + ux * (30 + s) + abs(uy) * k, ly + uy * (30 + s) + abs(ux) * k, s, img) for k in np.arange(-20, 20, 0.5)]
        got = [g for g in got if g is not None]
        sides.append((lx if ux else ly) + (ux or uy) * (30 + float(np.median(got))) if len(got) > 10 else None)
    if sides[2] is None:  # the top side lies in the stale rows: the lattice is square
        sides[2] = sides[3] - (sides[1] - sides[0])
    r = lambda *q: [round(float(a), 2) for a in q]
    shapes = [{"class": "lens", "kind": "ellipse", "x": r(x - rad, x + rad), "y": r(y - rad, y + rad)},
              {"class": "test_lattice", "x": r(sides[0], sides[1]), "y": r(sides[2], sides[3])}]
    head = {"specimen": "metalens", "seed": seed, "note": "Drafted by scripts/fit_metalens.py. World micrometres. Whole areas of "
            "pillars, not single pillars. The alignment cross is background.", "classes": {"background": 0, "lens": 1, "test_lattice": 2}}
    text = json.dumps(head)[:-1] + ', "shapes": [\n ' + ",\n ".join(map(json.dumps, shapes)) + "\n]}\n"
    json.loads(text)
    out.write_text(text)
    print(f"seed {seed}: lens centre {r(x, y)} radius {rad:.2f} ({len(p)} edge points, typically {np.median(off):.2f} um off), "
          f"lattice {r(sides[1] - sides[0], sides[3] - sides[2])} um at {r(sides[0], sides[2])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
