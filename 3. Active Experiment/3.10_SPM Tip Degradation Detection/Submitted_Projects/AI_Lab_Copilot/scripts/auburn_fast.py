"""Numba drop-ins for the hot loops of the Auburn 3.10 tip-degradation emulator (challenge 3.10).

The emulator (Box zip, extracted outside this repo) spends its time in three pure-numpy loops:

- `simulator.twin.dilate_rows`: Villarrubia dilation, one full-image numpy op per tip-kernel pixel.
  ~90 % of `simulate_scan`; 1-10 s per 1024^2 scan (debris tips: 127^2 kernel).
- `simulator.twin._parachute`: Python loop over columns.
- `evaluation.baseline.opening_1d`: `sliding_window_view` materialises an n x w array per cap radius.
  ~85 % of the baseline detector; ~11 s per streamed 1024-line scan.

The replacements do the same float64 additions and take max/min, so results are bit-identical
(checked in `__main__`). `dilate_rows` also skips kernel points that provably cannot raise any pixel of a
line: points are visited from the highest kernel value down, and a point whose row maximum plus kernel
value is at most the line's current minimum is dropped (exact, no approximation).

Usage:
    import auburn_fast; auburn_fast.patch()   # after sys.path holds the emulator's code/ dir
    # simulator.twin.simulate_scan and evaluation.baseline.BaselineDetector now use the fast paths.

Credit: the emulator is the starter package of challenge 3.10, SPM tip degradation detection, Microscopy Hackathon 3
(Mohtadin Hashemi, Auburn University). The functions here follow the structure of its functions named above and
replace them at run time; the package itself is not part of this repository.

Emulator location: env var AUBURN_ROOT, else ../HackathonNSF_ext/auburn/src next to this repo.
Needs numpy and numba only (plus the emulator for `patch()` and the self-check).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numba
import numpy as np

AUBURN_ROOT = Path(os.environ.get("AUBURN_ROOT",
                                  Path(__file__).resolve().parents[2] / "HackathonNSF_ext" / "auburn" / "src"))


def add_emulator_to_path(root: Path = AUBURN_ROOT) -> Path:
    """Put the emulator's code/ directory on sys.path; return the emulator root."""
    code = Path(root) / "code"
    if not code.is_dir():
        raise FileNotFoundError(f"Auburn emulator not found at {root}; set AUBURN_ROOT")
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    return Path(root)


@numba.njit(parallel=True, cache=True)
def _dilate_block(padded, rowmax, ki, kj, kv, start, stop, h, nx, out):
    """Dilate lines start..stop-1 by one kernel given as points (ki, kj, kv), kv sorted descending."""
    for yy in numba.prange(stop - start):
        y = start + yy
        best = np.full(nx, -np.inf)
        bound = -np.inf  # min over the line of best: points that cannot beat it are skipped
        for p in range(ki.size):
            r = y + 2 * h - ki[p]
            k = kv[p]
            if rowmax[r] + k <= bound:
                continue
            c0 = 2 * h - kj[p]
            for x in range(nx):
                v = padded[r, c0 + x] + k
                if v > best[x]:
                    best[x] = v
            if p < 8 or p % 32 == 0:
                bound = best.min()
        for x in range(nx):
            out[y, x] = best[x]


def make_dilate_rows(twin):
    """Return a drop-in for twin.dilate_rows bound to the emulator's own helpers."""
    from simulator.tips import half_width_px, tip_kernel

    def dilate_rows(surface, schedule, pixel_size_nm, *, half_width=None, scan_angle_deg=0):
        angle = twin._validate_scan_angle(scan_angle_deg)
        surface = np.asarray(surface, dtype=np.float64)
        if surface.ndim != 2 or surface.size == 0 or not np.isfinite(surface).all():
            raise ValueError("surface must be a finite, nonempty 2D array")
        scan_surface = twin._orient_for_scan(surface, angle)
        ny, nx = scan_surface.shape
        if len(schedule) != ny:
            raise ValueError("schedule needs one tip state per scan line")
        relief = float(np.ptp(scan_surface))
        if half_width is None:
            half_width = half_width_px(schedule, pixel_size_nm, relief) if relief else 0
        elif not isinstance(half_width, (int, np.integer)) or isinstance(half_width, bool) or half_width < 0:
            raise ValueError("half_width must be a nonnegative integer")
        h = int(half_width)
        padded = np.pad(scan_surface, h, constant_values=-np.inf)
        rowmax = padded.max(axis=1)
        image = np.empty((ny, nx), dtype=np.float32)
        kernels = {}  # schedules repeat states (e.g. debris before/after); reuse their point lists
        start = 0
        while start < ny:
            stop = start + 1
            while stop < ny and schedule[stop] == schedule[start]:
                stop += 1
            state = schedule[start]
            if state not in kernels:
                kernel = twin._orient_kernel(tip_kernel(state, pixel_size_nm, h).astype(np.float64), angle)
                ij = np.argwhere(kernel >= -relief)
                kv = kernel[ij[:, 0], ij[:, 1]]
                order = np.argsort(-kv, kind="stable")
                kernels[state] = (ij[order, 0].copy(), ij[order, 1].copy(), kv[order].copy())
            _dilate_block(padded, rowmax, *kernels[state], start, stop, h, nx, image)
            start = stop
        return image

    return dilate_rows


@numba.njit(parallel=True, cache=True)
def _parachute_nb(out, drop, retrace):
    ny, nx = out.shape
    for r in numba.prange(ny):
        if retrace:
            for x in range(nx - 2, -1, -1):
                out[r, x] = max(out[r, x], out[r, x + 1] - drop)
        else:
            for x in range(1, nx):
                out[r, x] = max(out[r, x], out[r, x - 1] - drop)


def parachute(height, drop, retrace):
    """Drop-in for twin._parachute: limit the descent per pixel along the scan direction."""
    out = np.array(height, dtype=np.float64)
    if drop:
        _parachute_nb(out, float(drop), bool(retrace))
    return out


@numba.njit(cache=True)
def opening_1d(z, element):
    """Drop-in for baseline.opening_1d (grey opening; +inf/-inf beyond the ends)."""
    n = z.size
    w = element.size
    half = w // 2
    eroded = np.empty(n)
    for i in range(n):
        m = np.inf
        for k in range(w):
            j = i + k - half
            if 0 <= j < n:
                v = z[j] - element[k]
                if v < m:
                    m = v
        eroded[i] = m
    out = np.empty(n)
    for i in range(n):
        m = -np.inf
        for k in range(w):
            j = i + k - half
            if 0 <= j < n:
                v = eroded[j] + element[w - 1 - k]
                if v > m:
                    m = v
        out[i] = m
    return out


def patch() -> None:
    """Swap the fast versions into the emulator modules (idempotent)."""
    add_emulator_to_path()
    from simulator import twin
    from evaluation import baseline
    if getattr(twin, "_auburn_fast", False):
        return
    twin._orig = (twin.dilate_rows, twin._parachute, baseline.opening_1d)
    twin.dilate_rows = make_dilate_rows(twin)
    twin._parachute = parachute
    baseline.opening_1d = lambda z, element: opening_1d(np.ascontiguousarray(z, dtype=np.float64),
                                                        np.ascontiguousarray(element, dtype=np.float64))
    twin._auburn_fast = True


if __name__ == "__main__":
    import time

    add_emulator_to_path()
    from simulator import twin
    from simulator.surfaces import generate_surface
    from simulator.tips import CLASSES, sample_tip_schedule
    from evaluation import baseline

    orig_dilate, orig_para, orig_open = twin.dilate_rows, twin._parachute, baseline.opening_1d
    fast_dilate = make_dilate_rows(twin)
    for kind, pitch in (("beads", 1.0), ("bacteria", 5.0), ("grating", 1.0)):
        S = generate_surface(kind, seed=1, shape=(192, 160), pixel_size_nm=pitch)
        for cls in CLASSES:
            sch, _ = sample_tip_schedule(cls, seed=3, n_lines=192, pixel_size_nm=pitch)
            for angle in (0, 90):
                s = sch if angle == 0 else sch[:1] * 160
                a = orig_dilate(S, s, pitch, scan_angle_deg=angle)
                b = fast_dilate(S, s, pitch, scan_angle_deg=angle)
                assert np.array_equal(a, b), (kind, cls, angle)
    rng = np.random.default_rng(0)
    H = rng.normal(size=(64, 300)).cumsum(axis=1)
    for retrace in (0, 1):
        assert np.array_equal(orig_para(H, 0.7, retrace), parachute(H, 0.7, retrace))
    for radius in baseline.RADII_NM:
        z = rng.normal(size=1000).cumsum()
        el = baseline.cap_profile(radius, 0.5)
        assert np.array_equal(orig_open(z, el), opening_1d(z, el))
    print("bit-identical: dilate_rows (5 classes x 3 surfaces x 0/90 deg), _parachute, opening_1d")

    S = generate_surface("beads", seed=1, shape=(1024, 1024), pixel_size_nm=1.0)
    for cls in ("gradual_blunting", "debris_pickup"):
        sch, _ = sample_tip_schedule(cls, seed=3, n_lines=1024)
        t = time.perf_counter(); a = orig_dilate(S, sch, 1.0); t0 = time.perf_counter() - t
        t = time.perf_counter(); b = fast_dilate(S, sch, 1.0); t1 = time.perf_counter() - t
        assert np.array_equal(a, b)
        print(f"dilate_rows 1024^2 beads {cls}: {t0:.2f} s -> {t1:.2f} s ({t0 / t1:.0f}x)")
