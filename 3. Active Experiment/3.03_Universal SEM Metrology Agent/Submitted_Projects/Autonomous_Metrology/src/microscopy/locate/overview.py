"""Stage map: photograph the whole specimen in two low-magnification frames.

WHY: the target can be anywhere on a 1.2 mm stage. The old search took 12 close-up tiles and judged each one
alone. At the lowest magnification (100x) one frame is 1.27 mm wide, so two frames, one above the other, show
everything at once. Seeing the whole layout is what lets `recognise.py` tell a bond pad from a comb.

Coordinates: the map is drawn in specimen ("world") coordinates with (0, 0) in the middle. Moving the stage by
+X moves the picture right, so the stage position that centres a point is MINUS its world position.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from microscopy import config, trace
from microscopy.imaging import pixel_size
from microscopy.instrument import Instrument
from microscopy.outage import keep_trying


@dataclass
class StageMap:
    image: np.ndarray  # float32 in [0, 1], row 0 at the top
    pixel_m: float  # metres per map pixel
    readouts: dict = field(default_factory=dict)  # of the last frame: focus and stage wd, so locate need not ask

    def to_stage(self, row: float, col: float) -> tuple[float, float]:
        """Stage (x, y) that puts this map pixel in the middle of the view."""
        h, w = self.image.shape
        return -(col - w / 2) * self.pixel_m, -(row - h / 2) * self.pixel_m


def take_overview(inst: Instrument, first: dict | None = None, tiles_y: tuple[float, ...] | None = None) -> StageMap:
    """Photograph the stage (one write + one image per tile). Leaves the view unrotated and untilted at low mag.

    `first`: more controls for the first frame's write (locate's beam settings), so they cost no write of their own.
    `tiles_y`: stageY of each frame; default +-OVERVIEW_STAGE_Y_M, which together cover the whole stage.
    """
    def photograph(stage_y: float, extra: dict) -> tuple[np.ndarray, dict]:
        # One write sets everything: flat, unrotated, zoomed out. Challenges also start with ~10 um of beam shift
        # (bsX, bsY), which would offset every position we report, so clear it here.
        inst.set(**extra, srot=0.0, rot=0.0, tilt=0.0, bsX=0.0, bsY=0.0, mag=config.OVERVIEW_MAG, res="1024x768",
                 stageX=0.0, stageY=stage_y)
        return inst.acquire()

    tiles = []
    for k, stage_y in enumerate(tiles_y or (config.OVERVIEW_STAGE_Y_M, -config.OVERVIEW_STAGE_Y_M)):
        extra = dict(first or {}) if k == 0 else {}
        img, ro = keep_trying(lambda y=stage_y, e=extra: photograph(y, e), "stage map")
        # Use where the stage says it IS, not where we asked it to go.
        at = ro.get("stage") or {}
        tiles.append((img.astype(np.float32) / 65535.0, float(at.get("x", 0.0)), float(at.get("y", stage_y))))
    stage_map = stitch(tiles, pixel_size(ro))
    stage_map.readouts = ro
    trace.emit("locate", "overview", params={"shape": list(stage_map.image.shape), "pixel_m": stage_map.pixel_m},
               why=f"mapped the stage in {len(tiles)} low-magnification frame(s)")
    return stage_map


def stitch(tiles: list[tuple[np.ndarray, float, float]], pixel_m: float) -> StageMap:
    """Combine (image, stage x, stage y) tiles into one map centred on world (0, 0). Overlaps are averaged."""
    h, w = tiles[0][0].shape
    offsets = [(round(-y / pixel_m), round(-x / pixel_m)) for _, x, y in tiles]  # (rows, cols) from the centre
    big_h = h + 2 * max(abs(r) for r, _ in offsets)
    big_w = w + 2 * max(abs(c) for _, c in offsets)
    total, count = np.zeros((big_h, big_w), np.float32), np.zeros((big_h, big_w), np.float32)
    for (img, _, _), (r, c) in zip(tiles, offsets, strict=True):
        top, left = (big_h - h) // 2 + r, (big_w - w) // 2 + c
        total[top : top + h, left : left + w] += img
        count[top : top + h, left : left + w] += 1
    background = float(np.median(tiles[0][0]))
    return StageMap(np.where(count > 0, total / np.maximum(count, 1), background).astype(np.float32), pixel_m)
