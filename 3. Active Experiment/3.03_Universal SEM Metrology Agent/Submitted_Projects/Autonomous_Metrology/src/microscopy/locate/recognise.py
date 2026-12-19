"""Recognise each target on the stage map by its SHAPE and SIZE.

WHY shapes and not saved coordinates: we only have recordings of one seed, and the scored specimens may be laid
out differently. "A bright square about 60 um wide" should still hold if it moves; "x = -0.43 mm" would not.

The 16 challenges need 8 recognisers:

    bond_pad      solid bright square                              um-asic-pad
    metal_window  largest bright block, split into 4 bands         um-asic-m1..m4-width
    comb          densest patch of HORIZONTAL lines                um-mems-*, um-tilt-height
    heater        densest patch of VERTICAL lines                  um-pic-spiral-pitch (spiral is buried below it)
    grating       wide end of a long thin wedge                    um-pic-grating-*
    cladding      small solid rectangle, wider than tall           um-pic-cladding
    lens          largest bright blob                              um-lens-diameter
    test_field    solid square beside the lens                     um-lens-period, um-lens-pillar-diameter

Everything assumes an unrotated view (take_overview makes sure of that). Sizes were read off the recordings in
fixtures/mini (seed 1) and given generous margins. Each recogniser returns (row, col, score) or None.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from microscopy.challenges import TargetSpec
from microscopy.locate.detect import Candidate
from microscopy.locate.overview import StageMap

UM = 1e-6
MIN_LINE_SCORE = 0.10  # live combs and heaters score 0.16 to 0.65; pure noise must stay below this (see tests)
MIN_CONTRAST = 5.0  # bright features / noise: an empty map gives 2.3, the recorded maps 10 to 63
DIM_LEVELS = (0.35, 0.25, 0.15)  # brightness cutoffs to try in turn: bright pads or wires can outshine the target
BLOCK_LEVEL = 0.15  # live, the metal window sat at only 0.24 (the pads outshine it) and noise at 0.03
MIN_BLOCK_M = 120 * UM  # lens and metal window are far bigger; dust clumps are far smaller
Hit = tuple[float, float, float]  # row, col, score (0..1, higher is a better match; not a probability)


# ---- building blocks ------------------------------------------------------
@dataclass
class Blob:
    """One connected bright region, with its bounding box in map pixels and its size in metres."""

    top: int
    left: int
    bottom: int
    right: int
    height_m: float
    width_m: float
    fill: float  # share of the bounding box that is bright: 1.0 = rectangle, 0.79 = circle, low = cross or frame
    mask: np.ndarray

    @property
    def centre(self) -> tuple[float, float]:
        return (self.top + self.bottom - 1) / 2, (self.left + self.right - 1) / 2

    @property
    def area_m2(self) -> float:
        return self.height_m * self.width_m * self.fill


def _square(op, mask: np.ndarray, n: int) -> np.ndarray:
    """Binary erosion or dilation by an n x n square as a row pass then a column pass: the same result as the square
    itself (a square is a row segment plus a column segment), but O(n) per pixel instead of O(n^2). The 32 px opening
    in _largest_block took 0.8 s of the 1.1-1.4 s that recognising the lens or metal window took on live maps."""
    return op(op(mask, np.ones((1, n), bool)), np.ones((n, 1), bool))


def _opening(mask: np.ndarray, n: int) -> np.ndarray:
    return _square(ndimage.binary_dilation, _square(ndimage.binary_erosion, mask, n), n)


def _closing(mask: np.ndarray, n: int) -> np.ndarray:
    return _square(ndimage.binary_erosion, _square(ndimage.binary_dilation, mask, n), n)


def _px(size_m: float, m: StageMap) -> int:
    """A length in metres as whole map pixels (at least 1)."""
    return max(round(size_m / m.pixel_m), 1)


def bright_mask(m: StageMap, level: float = 0.35) -> np.ndarray:
    """True where the map is clearly brighter than the empty specimen.

    Most of the map is empty, so its median is the background level. The threshold sits `level` of the way from
    there to the brightest features, which adapts to each specimen's contrast.
    """
    a = ndimage.gaussian_filter(ndimage.median_filter(m.image, 3), 1.0)  # median removes the speckle
    background, bright = np.percentile(a, (50, 99.8))  # 99.8: a lone pad covers well under 1 % of the map
    noise = 1.4826 * float(np.median(np.abs(a - background)))  # robust standard deviation
    if bright - background < MIN_CONTRAST * noise:
        return np.zeros(a.shape, bool)  # nothing here but noise
    return a > background + level * (bright - background)


def find_blobs(mask: np.ndarray, m: StageMap) -> list[Blob]:
    labels, _ = ndimage.label(mask)
    out = []
    for i, (rows, cols) in enumerate(ndimage.find_objects(labels), start=1):
        sub = labels[rows, cols] == i
        if sub.sum() < 12:  # a few pixels: noise
            continue
        out.append(Blob(rows.start, cols.start, rows.stop, cols.stop, sub.shape[0] * m.pixel_m,
                        sub.shape[1] * m.pixel_m, float(sub.mean()), sub))
    return out


def _solid_rectangles(m: StageMap, min_m: float, max_m: float, min_aspect: float, max_aspect: float) -> list[Blob]:
    """Filled rectangles in a size range. aspect = width / height."""
    for level in DIM_LEVELS:
        # Opening wipes out thin lines, so a pad still counts when a wire or frame touches it.
        mask = _opening(bright_mask(m, level), _px(6 * UM, m))
        found = [b for b in find_blobs(mask, m)
                 if min_m <= b.height_m <= max_m and min_m <= b.width_m <= max_m
                 and min_aspect <= b.width_m / b.height_m <= max_aspect and b.fill > 0.85]
        if found:
            return found
    return []


def _largest_block(m: StageMap) -> Blob | None:
    """Largest solid bright region: the lens or the metal window. Striped or dotted areas count as one block.

    Each step is there because a live map broke a simpler version:
    - smooth strongly: fine detail doesn't matter at this size, and on noisy maps the lens merged with the noise
    - cutoff also clear of the noise, not only a share of the brightest features
    - open with a 40 um square: with the standard detector the chip's outline glows, and it "won" as the largest block
    """
    a = ndimage.gaussian_filter(ndimage.median_filter(m.image, 3), _px(4 * UM, m))
    background, bright = np.percentile(a, (50, 99.8))
    noise = 1.4826 * float(np.median(np.abs(a - background)))
    if bright - background < MIN_CONTRAST * noise:
        return None
    mask = a > background + max(BLOCK_LEVEL * (bright - background), 4 * noise)
    size = _px(20 * UM, m)
    padded = np.pad(mask, 2 * size)  # padding: closing would otherwise eat into blocks at the map edge
    solid = _opening(_closing(padded, size), 2 * size)
    solid = solid[2 * size:-2 * size, 2 * size:-2 * size]
    big = [b for b in find_blobs(solid, m) if min(b.height_m, b.width_m) >= MIN_BLOCK_M and b.fill > 0.5]
    return max(big, key=lambda b: b.area_m2, default=None)


def _line_patch(m: StageMap, horizontal: bool, height_m: float, width_m: float) -> Hit | None:
    """Centre of the patch with the most parallel lines in one direction.

    Crossing a horizontal line changes the brightness vertically, and the other way round. So compare vertical
    with horizontal change, then average over a window the size of the structure: a single edge scores low,
    many parallel lines score high.
    """
    a = ndimage.gaussian_filter(ndimage.median_filter(m.image, 3), 0.7)
    lo, hi = np.percentile(a, (1, 99))
    a = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    down, across = np.abs(ndimage.sobel(a, axis=0)), np.abs(ndimage.sobel(a, axis=1))
    lines = down - across if horizontal else across - down
    # Score the upper, middle and lower third of the window separately and keep the worst. A comb has lines all the
    # way down; the folded springs beside it fill only one third, and once beat a faint comb on a live map.
    third = _px(height_m / 3, m)
    parts = ndimage.uniform_filter(np.clip(lines, -1, 1), (third, _px(width_m, m)), mode="constant")
    score = np.min([ndimage.shift(parts, (d, 0), order=0) for d in (-third, 0, third)], axis=0)
    best = float(score.max())
    if best < MIN_LINE_SCORE:
        return None
    # The score is nearly flat while the window slides within the structure, so its single highest pixel is
    # random. Take the middle of the whole plateau that contains it instead.
    plateau, _ = ndimage.label(score >= 0.9 * best)
    peak = np.unravel_index(int(np.argmax(score)), score.shape)
    row, col = ndimage.center_of_mass(plateau == plateau[peak])
    return float(row), float(col), min(best, 1.0)


# ---- one recogniser per target --------------------------------------------
def bond_pad(m: StageMap) -> Hit | None:
    pads = _solid_rectangles(m, 35 * UM, 130 * UM, 0.85, 1.18)
    if not pads:
        return None
    middle = m.image.shape[1] / 2
    best = min(pads, key=lambda b: abs(b.centre[1] - middle))  # all pads match; avoid the ones near the edge
    return (*best.centre, best.fill)


def metal_window(m: StageMap, level: int) -> Hit | None:
    """Band `level` (1 = leftmost) of the stepped window: M1 to M4 share its width equally."""
    b = _largest_block(m)
    if b is None:
        return None
    # A faint outline runs round the window and can stretch the block. It covers only a little of each column, so
    # take the width from the columns that are mostly bright.
    metal = np.flatnonzero(b.mask.mean(axis=0) > 0.5)
    if metal.size == 0:
        return None
    left, width = b.left + metal[0], metal[-1] - metal[0] + 1
    return b.centre[0], float(left + (level - 0.5) / 4 * width), b.fill


def comb(m: StageMap) -> Hit | None:
    return _line_patch(m, horizontal=True, height_m=150 * UM, width_m=50 * UM)


def heater(m: StageMap) -> Hit | None:
    return _line_patch(m, horizontal=False, height_m=150 * UM, width_m=150 * UM)


def grating(m: StageMap) -> Hit | None:
    """The coupler is a wedge that narrows into a waveguide; the grating teeth are at its WIDE end."""

    def ends(b: Blob) -> tuple[int, int]:
        """Bright pixels in the left and right third."""
        third = b.mask.shape[1] // 3
        return int(b.mask[:, :third].sum()), int(b.mask[:, -third:].sum())

    for level in DIM_LEVELS:
        mask = _opening(bright_mask(m, level), _px(4 * UM, m))
        wedges = [b for b in find_blobs(mask, m)
                  if 50 * UM <= b.width_m <= 250 * UM and 8 * UM <= b.height_m <= 50 * UM
                  and b.width_m > 3 * b.height_m and max(ends(b)) > 1.5 * min(ends(b))]  # one end clearly wider
        if wedges:
            break
    else:
        return None
    b = max(wedges, key=lambda w: w.area_m2)
    left, right = ends(b)
    inset = _px(10 * UM, m)  # step in from the end so the teeth fill the view
    return b.centre[0], float(b.left + inset if left > right else b.right - 1 - inset), b.fill


def cladding(m: StageMap) -> Hit | None:
    best = max(_solid_rectangles(m, 15 * UM, 90 * UM, 1.25, 2.5), key=lambda b: b.fill, default=None)
    return None if best is None else (*best.centre, best.fill)


def lens(m: StageMap) -> Hit | None:
    b = _largest_block(m)
    return None if b is None else (*b.centre, b.fill)


def test_field(m: StageMap) -> Hit | None:
    best = max(_solid_rectangles(m, 30 * UM, 130 * UM, 0.8, 1.25), key=lambda b: b.area_m2, default=None)
    return None if best is None else (*best.centre, best.fill)


test_field.__test__ = False  # the name starts with "test": tell pytest it is not one

RECOGNISERS = {
    "um-asic-pad": bond_pad,
    **{f"um-asic-m{k}-width": (lambda m, k=k: metal_window(m, k)) for k in (1, 2, 3, 4)},
    **dict.fromkeys(("um-mems-width", "um-mems-pitch", "um-mems-gap", "um-tilt-height"), comb),
    "um-pic-spiral-pitch": heater,
    **dict.fromkeys(("um-pic-grating-pitch", "um-pic-grating-duty"), grating),
    "um-pic-cladding": cladding,
    "um-lens-diameter": lens,
    **dict.fromkeys(("um-lens-period", "um-lens-pillar-diameter"), test_field),
}


def find_target(m: StageMap, spec: TargetSpec) -> Candidate | None:
    """The target's position on the map as a stage position, or None if nothing matches its description."""
    hit = RECOGNISERS[spec.challenge_id](m)
    if hit is None:
        return None
    row, col, score = hit
    x, y = m.to_stage(row, col)
    return Candidate(float(col), float(row), float(x), float(y), float(score), spec.feature)
