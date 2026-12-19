"""Fallback when no recogniser matches: the centre of whatever stands out from the empty specimen, ignoring dust.

WHY: the old fallback went to the spot with the most edges. A dust grain is a small, saturated disc, so its rim has
the strongest edges on the whole map, and the old fallback drove to dust. On the offline scenes it did so in most
cases (dust is drawn there as 40 bright discs, 4 to 24 um across), up to 1.2 mm from the target.

Two changes:
- dust is recognised by its shape and painted over with the background first: one or two small, bright, round
  grains. Nothing else on the map is all of that: pads are bigger and square, wires and metal lines are long and
  thin, faint arrays are dim
- the score is how much a patch differs from the background, not how sharp its edges are, and the answer is the
  middle of the whole region that stands out, not its single strongest pixel (which sits at a corner or an edge)
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from microscopy.locate.overview import StageMap

UM = 1e-6
GRAIN_RADIUS_M = 13 * UM  # offline dust grains are at most 24 um across; the smallest live pad is 35 um
DUST_LEVEL = 0.7  # dust is saturated: a 10 um grain reaches ~100 % of the way to the brightest pixel, the faint
#                    offline grating 50 % (grains under SPECK_M blur down to 70 % and are handled as specks)
EXTENT_LEVEL = 0.25  # judge the shape of everything this bright that touches the grain: dust lies on empty specimen,
#                      while the bright bits of a textured lens or a comb are part of a larger structure
DUST_COMPACT = 0.4  # area / area of the circle spanning the blob: 1 for a grain, 0.5 for two touching, <0.1 for a line
RECTANGLE_FILL = 0.95  # share of its box a blob covers: >= 0.97 for blurred rectangles, <= 0.94 for any grain
SPECK_M = 8 * UM  # below this a disc and a square look alike on the map, and no target is this small and saturated
DUST_GROW_M = 3 * UM  # also paint over the blurred rim
PATCH_M = 5 * UM  # averaging scale for "differs from the background": about the smallest offline target
PLATEAU = 0.5  # the region is everything at least this share of the peak score that touches the peak


def _robust(a: np.ndarray) -> tuple[float, float]:
    """Median and robust standard deviation (most of the map is empty, so these describe the background)."""
    mid = float(np.median(a))
    return mid, 1.4826 * float(np.median(np.abs(a - mid))) + 1e-12


def dust_mask(m: StageMap) -> np.ndarray:
    """True on dust grains (grown a little to cover their rim)."""
    a = ndimage.gaussian_filter(m.image, 1.0)
    background, noise = _robust(a)
    bright = float(np.percentile(a, 99.9))
    if bright - background < 5 * noise:
        return np.zeros(a.shape, bool)  # nothing bright enough to be dust
    core = a > background + DUST_LEVEL * (bright - background)
    labels, _ = ndimage.label(a > background + EXTENT_LEVEL * (bright - background))
    max_grain = GRAIN_RADIUS_M / m.pixel_m
    dust = np.zeros(a.shape, bool)
    for i, (rows, cols) in enumerate(ndimage.find_objects(labels), start=1):
        blob = labels[rows, cols] == i
        span = max(blob.shape)
        # A speck: blurring hides both its shape and how bright it really is (the smallest grain peaks at only 70 %).
        speck = span * m.pixel_m <= SPECK_M
        # Cut by the map edge, a grain is a sliver whose shape says nothing; and the stage can't reach the edge anyway.
        cut = span <= 2 * max_grain and (rows.start == 0 or cols.start == 0 or rows.stop == a.shape[0]
                                         or cols.stop == a.shape[1])
        thickness = float(ndimage.distance_transform_edt(np.pad(blob, 1)).max())  # radius of the largest disc inside
        compact = blob.sum() / (np.pi / 4 * span**2)
        # Pads and cladding are rectangles: they fill their box, a grain or two leave its corners empty.
        rectangle = blob.mean() >= RECTANGLE_FILL
        saturated = bool(core[rows, cols][blob].any())  # a faint target is not
        grains = (saturated and thickness <= max_grain and span <= 4 * max_grain and compact >= DUST_COMPACT
                  and not rectangle)
        if speck or cut or grains:
            dust[rows, cols] |= blob
    grow = max(round(DUST_GROW_M / m.pixel_m), 1)
    return ndimage.binary_dilation(dust, iterations=grow)


def salient_spot(m: StageMap) -> tuple[float, float, float]:
    """(row, col, score) of the middle of the region that differs most from the background, dust removed.

    score: peak difference in units of the background noise, squashed to 0..1 (not a probability).
    """
    background, _ = _robust(m.image)
    clean = np.where(dust_mask(m), background, m.image)
    a = ndimage.gaussian_filter(clean, 1.0)  # no median filter: it would erase lines one pixel wide
    level, _ = _robust(a)
    energy = ndimage.gaussian_filter((a - level) ** 2, max(PATCH_M / m.pixel_m, 1.0))
    base, spread = _robust(energy)
    z = (energy - base) / spread
    peak = np.unravel_index(int(np.argmax(z)), z.shape)
    region, _ = ndimage.label(z >= PLATEAU * z[peak])
    row, col = ndimage.center_of_mass(region == region[peak])
    return float(row), float(col), float(z[peak] / (z[peak] + 10.0))
