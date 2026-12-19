"""Multi-view fusion of cached probability maps (PREREGISTRATION.md section 5).

Each added view's map is aligned to the reference (bse_low) map by the integer shift with
the highest zero-mean normalised cross-correlation within +-max_shift px (image only, no
label). If every pair passes (peak finite, at least min_peak, not on the edge of the
search window), the aligned maps are averaged pixel by pixel on the reference grid and the
fraction is the share of fused pixels above the threshold. If any pair fails, the estimate
is the mean of the per-view fractions and no fused map exists.

numpy and OpenCV only; this module never imports torch.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

REFERENCE = "bse_low"
MAX_SHIFT = 32
MIN_PEAK = 0.3
THRESHOLD = 0.5


@dataclass(frozen=True)
class Shift:
    """The added map's pixel (y, x) lies on the reference's pixel (y + dy, x + dx)."""

    dy: int
    dx: int
    peak: float
    ok: bool
    reason: str


@dataclass
class Alignment:
    views: tuple  # reference first
    shifts: dict  # added view -> Shift
    stack: np.ndarray  # (n_views, H, W) float32 on the reference grid, 0 where not covered
    covered: np.ndarray  # (n_views, H, W) bool; row 0 (the reference) is all True
    all_ok: bool


@dataclass
class Fusion:
    fraction: float
    mode: str  # "single", "pixel" or "fraction_mean"
    fused_map: np.ndarray | None  # float64; the reference map itself in "single"; None in "fraction_mean"
    views: tuple  # reference first
    shifts: dict  # added view -> Shift
    per_view_fractions: dict  # view -> mean(p > threshold) of its own unshifted map


def _pair(ref, added, max_shift: int) -> tuple[np.ndarray, np.ndarray]:
    ref = np.asarray(ref, dtype=np.float32)
    added = np.asarray(added, dtype=np.float32)
    if ref.ndim != 2 or ref.shape != added.shape:
        raise ValueError(f"maps must be 2-D and the same shape, got {ref.shape} and {added.shape}")
    h, w = ref.shape
    if max_shift < 1 or h <= 2 * max_shift or w <= 2 * max_shift:
        raise ValueError(f"max_shift {max_shift} does not fit a {h} x {w} map")
    return ref, added


def ncc_surface(ref, added, max_shift: int = MAX_SHIFT) -> np.ndarray:
    """(2 max_shift + 1)^2 zero-mean NCC. Index (iy, ix): the added map's pixel (y, x) lies on
    the reference's pixel (y + iy - max_shift, x + ix - max_shift)."""
    ref, added = _pair(ref, added, max_shift)
    h, w = ref.shape
    template = np.ascontiguousarray(added[max_shift:h - max_shift, max_shift:w - max_shift])
    return cv2.matchTemplate(np.ascontiguousarray(ref), template, cv2.TM_CCOEFF_NORMED)


def estimate_shift(ref, added, max_shift: int = MAX_SHIFT, min_peak: float = MIN_PEAK) -> Shift:
    """Integer shift of `added` onto `ref` at the NCC peak. ok only if the peak is finite,
    >= min_peak and strictly inside the search window. A constant map or a non-finite value
    gives ok False with peak 0.0 (never an exception or NaN)."""
    ref, added = _pair(ref, added, max_shift)
    h, w = ref.shape
    if not (np.isfinite(ref).all() and np.isfinite(added).all()):
        return Shift(0, 0, 0.0, False, "non-finite value in a map")
    template = added[max_shift:h - max_shift, max_shift:w - max_shift]
    if ref.min() == ref.max() or template.min() == template.max():
        return Shift(0, 0, 0.0, False, "constant map (zero variance)")
    surface = ncc_surface(ref, added, max_shift)
    finite = np.isfinite(surface)
    if not finite.any():
        return Shift(0, 0, 0.0, False, "no finite correlation")
    iy, ix = np.unravel_index(np.argmax(np.where(finite, surface, -np.inf)), surface.shape)
    dy, dx, peak = int(iy) - max_shift, int(ix) - max_shift, float(surface[iy, ix])
    problems = []
    if not peak >= min_peak:
        problems.append(f"peak {peak:.3f} < {min_peak}")
    if abs(dy) >= max_shift or abs(dx) >= max_shift:
        problems.append(f"peak on the edge of the +-{max_shift} px search window")
    return Shift(dy, dx, peak, not problems, "; ".join(problems) or "ok")


def shift_onto(added, dy: int, dx: int) -> tuple[np.ndarray, np.ndarray]:
    """Move pixel (y, x) of `added` to (y + dy, x + dx) on the reference grid: integer shift,
    no interpolation, no wrap-around. Returns the float32 map (0 where nothing lands) and the
    coverage mask."""
    a = np.asarray(added, dtype=np.float32)
    h, w = a.shape
    out = np.zeros((h, w), np.float32)
    covered = np.zeros((h, w), bool)
    if abs(dy) >= h or abs(dx) >= w:
        return out, covered
    dst = (slice(max(dy, 0), h + min(dy, 0)), slice(max(dx, 0), w + min(dx, 0)))
    src = (slice(max(-dy, 0), h - max(dy, 0)), slice(max(-dx, 0), w - max(dx, 0)))
    out[dst] = a[src]
    covered[dst] = True
    return out, covered


def _ordered(maps, reference: str) -> list[str]:
    if reference not in maps:
        raise ValueError(f"reference view {reference!r} not in {list(maps)}")
    shape = np.shape(maps[reference])
    if len(shape) != 2 or any(np.shape(maps[v]) != shape for v in maps):
        raise ValueError(f"maps must be 2-D and the same shape: { {v: np.shape(m) for v, m in maps.items()} }")
    return [reference] + [v for v in maps if v != reference]


def align_views(maps, reference: str = REFERENCE, max_shift: int = MAX_SHIFT,
                min_peak: float = MIN_PEAK) -> Alignment:
    """Every view on the reference grid, with its coverage. A pair's shift is applied only if
    the pair passes the test; a failed pair is left unshifted, and all_ok is then False
    (fuse_views does not use the stack in that case)."""
    views = _ordered(maps, reference)
    ref = np.asarray(maps[reference], dtype=np.float32)
    stack, covered, shifts = [ref], [np.ones(ref.shape, bool)], {}
    for view in views[1:]:
        s = estimate_shift(ref, maps[view], max_shift, min_peak)
        shifts[view] = s
        if s.ok:
            m, c = shift_onto(maps[view], s.dy, s.dx)
        else:
            m, c = np.asarray(maps[view], dtype=np.float32), np.ones(ref.shape, bool)
        stack.append(m)
        covered.append(c)
    return Alignment(tuple(views), shifts, np.stack(stack), np.stack(covered),
                     all(s.ok for s in shifts.values()))


def fuse_views(maps, reference: str = REFERENCE, threshold: float = THRESHOLD,
               max_shift: int = MAX_SHIFT, min_peak: float = MIN_PEAK) -> Fusion:
    """Preregistered fused fraction of an ordered dict view -> probability map (reference
    included). One view: mean(p > threshold). All pairs pass: pixel mean over the views
    covering each pixel (the reference covers all, so border strips use fewer views).
    Any pair fails: mean of the per-view fractions, no fused map."""
    views = _ordered(maps, reference)
    fractions = {v: float(np.mean(np.asarray(maps[v], dtype=np.float32) > threshold)) for v in views}
    if len(views) == 1:
        return Fusion(fractions[reference], "single", np.asarray(maps[reference], dtype=np.float64),
                      tuple(views), {}, fractions)
    a = align_views(maps, reference, max_shift, min_peak)
    if not a.all_ok:
        return Fusion(float(np.mean([fractions[v] for v in views])), "fraction_mean", None,
                      a.views, a.shifts, fractions)
    fused = a.stack.sum(axis=0, dtype=np.float64) / a.covered.sum(axis=0)
    return Fusion(float(np.mean(fused > threshold)), "pixel", fused, a.views, a.shifts, fractions)
