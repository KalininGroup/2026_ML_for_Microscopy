"""Reconstruction after the scan for challenge 3.10: Villarrubia blind tip estimation per segment.

    from copilot.detect.segment_tip import reconstruct
    out = reconstruct(trace, retrace, split, pixel_size_nm)   # {"tip_radius_per_line", "surface"} in nm

`TipEventDetector.finalize` calls it with split = its first alarm line (p_deg >= TAU), or n_lines without one.

Segments: lines [0, split) are the pre-event segment; lines [split, n) are cut into blocks of BLOCK lines (a last
remnant shorter than BLOCK / 2 joins the block before it). Each segment gets its own Villarrubia estimate
(`copilot.tip.villarrubia.estimate_tip`, partial mode, flat start, i.e. restarted per segment) on the levelled
image, with a (2h+1)^2 kernel, h = HALF_NM / pixel size (33 x 33 px at 1 nm/px, 7 x 7 at 5 nm/px), and
threshold THRESH_SIGMAS x sigma (sigma: per-sample noise from the trace-retrace difference).

Radius. The scored radius is R_eff = max(cap radius, plateau radius) (spec section 4). A blind estimate is only an
outer bound: where the scene has no feature sharper than the tip it returns the scene's sharpest feature, so its
absolute radius is biased up and depends on the scene. Hence the radius of a block is read relative to the same
scan before the event: R = R0 + (R_block - R_ref), R_ref fitted on the last REF_LINES lines before the split
(where the tip is assumed nominal, R0 = 2 nm). The fitted radius of an estimate is the radius of the 15 deg
sphere-capped cone (Auburn tip model) that best matches it in least squares, over kernel pixels shallower than
0.6 x the segment's relief (deeper offsets are never touched), with a free offset in [-thresh, 0] (noise lowers
the neighbours of the apex by up to about thresh). If either estimate pins nothing (fit at the grid's blunt end,
or fewer than 4 kernel pixels below 2 x thresh), the block gets FALLBACK_NM, the typical post-event radius of
our generated scans. Values are clipped to [R0, 40 nm], made non-decreasing over the blocks (damage persists),
and lines before the split keep R0.

Surface. Each segment's levelled lines are eroded by that segment's own raw tip estimate (Villarrubia surface
reconstruction; the outer bound erodes less than the true tip would, so it never over-sharpens). The pre-event
segment uses one estimate from all its lines.

Constants were chosen on our generated `tune` list (scans 0-119, classes 1-4, not official data); see the
handover note of work package A "Villarrubia per segment in finalize". Levelling, channel merge and the isotonic
fit are the organisers' baseline functions (evaluation/baseline.py), copied so the detector does not need the
emulator on the path.

Credit: `combine_channels`, `level_image` and `isotonic_increasing` come from the starter package of challenge 3.10, SPM tip
degradation detection, Microscopy Hackathon 3 (Mohtadin Hashemi, Auburn University). They are not covered by the
licence of this repository.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from copilot.tip import villarrubia

if TYPE_CHECKING:
    from copilot.contracts import TipMap

R0_NM = 2.0             # nominal apex radius (spec)
HALF_NM = 16.0          # kernel half-width in nm
THRESH_SIGMAS = 2.0     # Villarrubia threshold in units of the line noise
BLOCK = 128             # lines per post-event block
REF_LINES = 256         # lines before the split used as the radius reference
FALLBACK_NM = 18.0      # post-event radius when the estimates pin nothing (tune list fit)
MAX_RADIUS_NM = 40.0    # largest damaged radius the generator draws
_RGRID = np.geomspace(1.0, 100.0, 120)


def combine_channels(row_trace: np.ndarray, row_retrace: np.ndarray) -> tuple[np.ndarray, float]:
    """(line, sigma): pointwise min of trace and offset-aligned retrace; per-sample noise (organisers' baseline)."""
    trace = np.asarray(row_trace, dtype=np.float64)
    retrace = np.asarray(row_retrace, dtype=np.float64)
    difference = trace - retrace
    offset = np.median(difference)
    spread = np.median(np.abs(difference - offset))
    return np.minimum(trace, retrace + offset), 1.4826 * spread / np.sqrt(2.0)


def level_image(trace: np.ndarray, retrace: np.ndarray) -> np.ndarray:
    """Line offsets and a quadratic fast-axis background removed (organisers' baseline `level_image`)."""
    z = np.array([combine_channels(a, b)[0] for a, b in zip(trace, retrace)])
    steps = np.median(np.diff(z, axis=0), axis=1)
    z[1:] -= np.cumsum(steps)[:, None]
    x = np.linspace(-1.0, 1.0, z.shape[1])
    column = np.median(z, axis=0)
    keep = np.ones(x.size, dtype=bool)
    for _ in range(3):
        fit = np.polyfit(x[keep], column[keep], 2)
        error = column - np.polyval(fit, x)
        spread = 1.4826 * np.median(np.abs(error[keep] - np.median(error[keep]))) + 1e-9
        keep = np.abs(error - np.median(error[keep])) < 3.0 * spread
        if keep.sum() < x.size // 4:
            keep[:] = True
            break
    z -= np.polyval(np.polyfit(x[keep], column[keep], 2), x)[None, :]
    return z


def isotonic_increasing(values: np.ndarray) -> np.ndarray:
    """Least-squares non-decreasing fit (pool adjacent violators; organisers' baseline)."""
    blocks: list[list[float]] = []
    for value in values:
        blocks.append([float(value), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            mean, weight = blocks.pop()
            blocks[-1][0] = (blocks[-1][0] * blocks[-1][1] + mean * weight) / (blocks[-1][1] + weight)
            blocks[-1][1] += weight
    return np.concatenate([np.full(int(w), m) for m, w in blocks])


def _depth(r: np.ndarray, radius: float, half_angle_deg: float = 15.0) -> np.ndarray:
    """Depth below the apex of a sphere-capped cone at lateral distance r (Auburn tip model)."""
    a = np.radians(half_angle_deg)
    tangent = radius * np.cos(a)
    cap = radius - np.sqrt(radius ** 2 - np.minimum(r, tangent) ** 2)
    return cap + np.maximum(r - tangent, 0.0) / np.tan(a)


def fit_radius(tip: np.ndarray, pixel_size_nm: float, thresh: float, max_depth: float) -> tuple[float, int]:
    """(radius, n_pinned): cone-sphere radius closest to the estimate; kernel pixels below 2 x thresh."""
    h = tip.shape[0] // 2
    ax = np.arange(-h, h + 1) * pixel_size_nm
    r = np.hypot(ax[None, :], ax[:, None]).ravel()
    t = tip.ravel()
    keep = (r > 0) & (r <= h * pixel_size_nm) & (t > -max_depth)
    r, t = r[keep], t[keep]
    pinned = int(np.sum(t < -2.0 * thresh))
    best, radius = np.inf, float(_RGRID[-1])
    if r.size == 0:
        return radius, pinned
    for candidate in _RGRID:
        d = t + _depth(r, candidate)
        c = float(np.clip(d.mean(), -thresh, 0.0))
        err = float(np.mean((d - c) ** 2))
        if err < best:
            best, radius = err, float(candidate)
    return radius, pinned


def segments(n_lines: int, split: int) -> list[tuple[int, int]]:
    """[(0, split)] then blocks of BLOCK lines up to n_lines; a short remnant joins the last block."""
    out = [(0, split)] if split > 0 else []
    a = split
    while a < n_lines:
        b = min(a + BLOCK, n_lines)
        if n_lines - b < BLOCK // 2:
            b = n_lines
        out.append((a, b))
        a = b
    return out


def reconstruct(trace: np.ndarray, retrace: np.ndarray, split: int, pixel_size_nm: float,
                estimate: Callable[..., TipMap | None] | None = None) -> dict[str, np.ndarray]:
    """Per-line radius and eroded surface (both float32, nm) with the tip event at line `split`.

    estimate(trace, retrace, first, last, split, pixel_size_nm): another tip estimate for lines first..last-1 after the
    split, as `contracts.TipMap`, or None to keep the Villarrubia estimate of that block. The kernel counts only down to
    its valid_depth_nm; without a radius the Villarrubia radius stays. Track T's network plugs in here.
    """
    trace = np.asarray(trace, dtype=np.float64)
    retrace = np.asarray(retrace, dtype=np.float64)
    n = trace.shape[0]
    split = int(min(max(split, 1), n))
    px = float(pixel_size_nm)
    image = level_image(trace, retrace)
    sigma = float(np.median([combine_channels(a, b)[1] for a, b in zip(trace[::8], retrace[::8])]))
    thresh = max(THRESH_SIGMAS * sigma, 1e-6)
    h = max(2, int(round(HALF_NM / px)))
    step = villarrubia.default_step(image)  # one height grid for every segment

    def blind(rows: np.ndarray) -> np.ndarray:
        return villarrubia.estimate_tip(rows, 2 * h + 1, thresh, height_step=step)[0]

    def radius_of(rows: np.ndarray, tip: np.ndarray) -> tuple[float, int]:
        relief = float(np.percentile(rows, 99.5) - np.percentile(rows, 0.5))
        return fit_radius(tip, px, thresh, 0.6 * relief)

    radius = np.full(n, R0_NM)
    surface = image.copy()
    segs = segments(n, split)
    tips = [blind(image[a:b]) for a, b in segs]
    given = [None if estimate is None or a < split else estimate(trace, retrace, a, b, split, px) for a, b in segs]
    if split < n:
        ref_rows = image[max(0, split - REF_LINES):split]
        ref = radius_of(ref_rows, blind(ref_rows))
        values = []
        for (a, b), tip, other in zip(segs[1:], tips[1:], given[1:]):
            if other is not None and other.radius_nm is not None:
                values.append(float(np.clip(other.radius_nm, R0_NM, MAX_RADIUS_NM)))
                continue
            r_block, pinned = radius_of(image[a:b], tip)
            if max(ref[0], r_block) >= _RGRID[-1] or min(ref[1], pinned) < 4:
                values.append(FALLBACK_NM)
            else:
                values.append(float(np.clip(R0_NM + r_block - ref[0], R0_NM, MAX_RADIUS_NM)))
        # a stated fallback of the other estimate does not count where another block has a real one: it takes the radius
        # of the block before it (or of the first real one), so an early 18 nm cannot hold later blocks up
        real = [k for k, other in enumerate(given[1:]) if other is None or not other.radius_is_fallback]
        if real:
            values = [values[max((j for j in real if j <= k), default=real[0])] for k in range(len(values))]
        lines = np.concatenate([np.full(b - a, v) for (a, b), v in zip(segs[1:], values)])
        radius[split:] = isotonic_increasing(lines)
    for (a, b), tip, other in zip(segs, tips, given):
        if other is not None:
            tip = np.asarray(other.eroding_kernel(), np.float64)
        half = tip.shape[0] // 2
        lo, hi = max(a - half, 0), min(b + half, n)
        surface[a:b] = villarrubia.erode(image[lo:hi], tip, step)[a - lo:b - lo]
    return {"tip_radius_per_line": radius.astype(np.float32), "surface": surface.astype(np.float32)}
