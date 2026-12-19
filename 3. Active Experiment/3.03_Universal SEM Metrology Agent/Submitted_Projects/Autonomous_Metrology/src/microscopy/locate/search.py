"""Old search strategy, kept for comparison (solve() now uses overview.py + recognise.py).

BASELINE: raster the whole stage at low mag, go to the most structured spot.

Cost: 1 + nx*ny + 1 writes (default 14).
"""

from __future__ import annotations

from microscopy import trace
from microscopy.challenges import TargetSpec
from microscopy.instrument import Instrument
from microscopy.locate.detect import Candidate, find_candidates

STAGE_LIM = 5.5e-4


def raster_search(inst: Instrument, spec: TargetSpec | None, mag: float = 300.0,
                  grid: tuple[int, int] = (3, 4)) -> Candidate | None:
    inst.set(srot=0.0, rot=0.0, tilt=0.0, mag=mag)  # geometry helpers need an unrotated view
    best: Candidate | None = None
    nx, ny = grid
    for j in range(ny):
        for i in range(nx):
            x = -STAGE_LIM + 2 * STAGE_LIM * (i + 0.5) / nx
            y = -STAGE_LIM + 2 * STAGE_LIM * (j + 0.5) / ny
            inst.move_to(x, y)
            img, ro = inst.acquire()
            cands = find_candidates(img, ro, spec, k=1)
            if cands and (best is None or cands[0].score > best.score):
                best = cands[0]
            trace.emit("locate", "raster_tile", params={"x": x, "y": y, "best": cands[0].to_dict() if cands else None})
    if best is not None:
        inst.move_to(max(min(best.stage_x, 6e-4), -6e-4), max(min(best.stage_y, 6e-4), -6e-4))
    return best
