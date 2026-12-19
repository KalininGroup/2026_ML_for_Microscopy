"""Draft asic geometry files: the M1-M4 track bands in the passivation window, and the bond pads.

    PYTHONPATH=src uv run python scripts/fit_asic.py runs/sam/train/asic/2 segmentation/geometry/asic-2.json

Labels whole BANDS of tracks, not single tracks: at challenge zoom a track is only a few pixels wide, finer than SAM's
mask output (1/4 of the image resolution). A bond pad is the full aluminium square, including the fainter rim under the
passivation, as the challenge defines it. Check the overlays by eye.
"""

from __future__ import annotations

import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
from fit_soimems import View
from scipy.ndimage import gaussian_filter1d

STALE = 120  # top rows can still show the previous settings
WINDOW_Y = (-250.0, 150.0)  # from the wide views (1.3 um pixels); the same on all seeds


def jump(v: View, axis: str, at: float, lo: float, hi: float, reach: float = 3.0) -> float:
    """Position (um) of the biggest brightness change within `reach` of `at`, averaged over lo..hi across it."""
    q, n, c = ((v.a[v.row(lo) : v.row(hi) + 1].mean(0), 512, v.cx) if axis == "x"
               else (v.a[:, v.col(lo) : v.col(hi) + 1].mean(1), 384, v.cy))
    d = np.abs(np.diff(gaussian_filter1d(q, 0.7)))
    p = (np.arange(len(d)) + 1 - n) * v.px + c
    near = np.where(np.abs(p - at) < reach, d, 0)
    return float(p[near.argmax()])


# rough outer left, outer right edge of the first pad and pad spacing (None: no neighbour in view), read off the images
PADS = {1: (-481.8, -414.8, 111.7), 2: (-486.2, -416.2, None), 3: (-457.4, -376.5, 118.9),
        4: (-437.4, -375.3, None), 6: (-479.9, -409.7, None), 7: (-496.0, -415.4, 113.2)}


def main() -> int:
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    seed = int(d.name)
    left, right, pad = (View(d, f"{n}_15000V_etd") for n in ("bands_left", "bands_right", "pad"))
    y = list(WINDOW_Y)
    window = (jump(left, "x", 299.8, -100, 20, 1.5), jump(right, "x", 539.6, -100, 20))
    # the window is a staircase of five equal steps: M1, M2, M3, M4 and an empty one
    walls = np.linspace(*window, 6)
    seen = [jump(v, "x", w, -100, 20, 1.2) for v, w in ((left, walls[1]), (left, walls[2]), (right, walls[3]), (right, walls[4]))]
    m = list(pairwise(walls))[:4]
    g0, g1, pitch = PADS[seed]
    top = jump(pad, "y", -560, g0 + 8, g0 + 25)
    x0, x1 = jump(pad, "x", g0, top + 8, top + 40, 1.2), jump(pad, "x", g1, top + 8, top + 40, 1.2)
    bottom = jump(pad, "y", top + x1 - x0, g0 + 4, g0 + 15, 1.5)
    r = lambda v: [round(float(a), 2) for a in v]
    shapes = [{"class": "open_window", "x": r(window), "y": y}]
    shapes += [{"class": f"m{k + 1}_band", "x": r(b), "y": y} for k, b in enumerate(m)]
    p = {"class": "bond_pad", "x": r((x0, x1)), "y": r((top, bottom))}
    shapes.append(p | ({"repeat_x": [2, pitch]} if pitch else {}))
    head = {"specimen": "asic", "seed": seed, "note": "Drafted by scripts/fit_asic.py. World micrometres. Whole steps of tracks, "
            "not single tracks. Only the first bond pads are listed: do not use views further right than x = -330 along the pad row.",
            "classes": {"background": 0, "m1_band": 1, "m2_band": 2, "m3_band": 3, "m4_band": 4, "bond_pad": 5, "open_window": 6}}
    text = json.dumps(head)[:-1] + ', "shapes": [\n ' + ",\n ".join(map(json.dumps, shapes)) + "\n]}\n"
    json.loads(text)
    out.write_text(text)
    print(f"seed {seed}: window {r(window)}, steps {r(walls)}, seen at {r(seen)}, pad {r((x0, x1))} x {r((top, bottom))} "
          f"= {x1 - x0:.1f} x {bottom - top:.1f} um")
    return 0


if __name__ == "__main__":
    sys.exit(main())
