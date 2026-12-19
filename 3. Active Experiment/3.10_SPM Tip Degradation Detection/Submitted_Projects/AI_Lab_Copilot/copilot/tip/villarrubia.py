"""Villarrubia blind tip reconstruction (BTR), numba port on integer heights.

Reference: J. S. Villarrubia, "Algorithms for scanned probe microscope image
simulation, surface reconstruction, and tip estimation", J. Res. Natl. Inst.
Stand. Technol. 102, 425-454 (1997). Villarrubia's code is US-government work
in the public domain. This module is written from the algorithm in that paper;
Gwyddion's GPL `morph_lib.c` was not copied.

Conventions (match Auburn `simulator/tips.py`, `simulator/twin.py`, D-004):
- Arrays are indexed [row y (slow axis), column x (fast axis)].
- A tip is a kernel T[ky, kx] with odd sides, T <= 0 and the apex at the
  centre T[ky // 2, kx // 2] = 0. T[i, j] is the tip height at offset
  u = j - kx // 2 (columns), v = i - ky // 2 (rows), exactly as Auburn's
  `tip_kernel`, so a kernel lobe at (+u, +v) draws a ghost at (+u, +v).
- Imaging (dilation): I(x) = max_u [S(x - u) + T(u)]; the surface is absent
  (-inf) outside the image.
- Reconstruction (erosion): R(y) = min_u [I(y + u) - T(u)]; the image is
  taken as +inf outside its borders (no constraint), as Auburn `erode_rows`.
- Opening: open(I, T) = dilate(erode(I, T), T) <= I.
- Heights are in image units (nm for Auburn data). They are quantised to
  int64 steps of `height_step` (default (max - min) / 10000 of the image, as
  Gwyddion's wrapper does); all morphology runs on these integers with max,
  min, + and -, so results are bit-identical across runs and thread counts.

Tip estimation (Villarrubia eq. for the refinement of an outer bound):
for an image point x the contact u* is unknown, but every tip offset d obeys
    T(d) <= I(x + d - u*) - I(x) + T(u*),
so T(d) <= max over admissible contacts u of the right-hand side, + thresh.
A contact u is admissible if the apex image at x - u, where the touched
surface point sits, is consistent with it: I(x) - I(x - u) <= T(u) + thresh
(the w = 0 case of I(x - u + w) >= S(x - u) + T(w), the only test that holds
for any outer bound T). DEVIATION from the original/Gwyddion: they use no
thresh in this test; noise then rules out the true contact on steep flanks
and carves the tip far below the truth (seen in the self-check: 11 nm error
at 0.05 nm noise in full mode). The price: tip pixels that drop less than
thresh from the apex over one pixel cannot be told from the apex, a
resolution limit of about thresh per pixel near the apex (noise-free
spikes all give the same blur; noisy repeats average it out via the min).
Image values outside the image are unknown: such contacts stay admissible
and such offsets d get no bound. Starting from a flat-topped tip (all
zeros) the estimate only ever shrinks.

Scheduling differs from the original's in-place (Gauss-Seidel) sweep: each
outer iteration refines all candidate points against one snapshot of the tip
and takes the elementwise minimum of all bounds. min is
exact and order-free, so the points run in parallel and the result is still
independent of thread count. Each point bound is exactly Villarrubia's, so
the fixed point is an outer bound of the same kind.

- partial=True: candidates are image local maxima only (Villarrubia's
  `useit`: maximum of a (2d+1)^2 window, d = max(max(ky, kx) // 10, 1),
  rejected if more than 1/5 of the window ties = flat).
- partial=False: partial first, then all points with I - open(I, T) > thresh,
  repeated until no point refines.

Certainty map (Villarrubia `icmap`): for each image point count the tip
offsets that touch the reconstructed surface (gap <= thresh); exactly one
contact certifies the surface pixel touched.

Self-check (exactness vs scipy, synthetic recovery, determinism, timing), from
the repo root: `conda run -n microhack python -m copilot.tip.villarrubia`.
Moved here unchanged from `scripts/villarrubia.py` (2026-12-15).
"""
from __future__ import annotations

import time

import numba
import numpy as np

NEG = np.int64(-(1 << 60))  # stands for -inf in integer heights
POS = np.int64(1 << 60)     # stands for +inf
N_CHUNKS = 64               # fixed work split for the parallel min-reduction


# ---------------------------------------------------------------- quantisation

def default_step(image: np.ndarray) -> float:
    """Gwyddion-style height step: (max - min) / 10000, or 1.0 for a flat image."""
    span = float(np.max(image) - np.min(image))
    return span / 10000.0 if span > 0 else 1.0


def quantise_image(image: np.ndarray, step: float) -> np.ndarray:
    """Image heights -> int64 steps relative to the image minimum (rounded)."""
    z = np.asarray(image, dtype=np.float64)
    return np.round((z - z.min()) / step).astype(np.int64)


def quantise_tip(tip: np.ndarray, step: float) -> np.ndarray:
    """Tip heights -> int64 steps, rounded up so an outer bound stays one."""
    return np.ceil(np.asarray(tip, dtype=np.float64) / step - 1e-9).astype(np.int64)


def _check_tip_shape(tip_shape: int | tuple[int, int]) -> tuple[int, int]:
    ky, kx = (tip_shape, tip_shape) if np.isscalar(tip_shape) else tuple(tip_shape)
    ky, kx = int(ky), int(kx)
    if ky < 1 or kx < 1 or ky % 2 == 0 or kx % 2 == 0:
        raise ValueError("tip_shape sides must be positive odd integers")
    return ky, kx


# ------------------------------------------------------------ morphology (int)

@numba.njit(parallel=True, cache=True)
def _dilate(s, t, rows):
    """I(y, x) = max_u [S((y, x) - u) + T(u)] on rows where rows[y]; else NEG."""
    ny, nx = s.shape
    ky, kx = t.shape
    hy, hx = ky // 2, kx // 2
    out = np.full((ny, nx), NEG, dtype=np.int64)
    for y in numba.prange(ny):
        if not rows[y]:
            continue
        for x in range(nx):
            best = NEG
            for i in range(ky):
                yy = y - (i - hy)
                if yy < 0 or yy >= ny:
                    continue
                for j in range(kx):
                    xx = x - (j - hx)
                    if xx < 0 or xx >= nx:
                        continue
                    sv = s[yy, xx]
                    if sv <= NEG or sv >= POS:
                        continue
                    v = sv + t[i, j]
                    if v > best:
                        best = v
            out[y, x] = best
    return out


@numba.njit(parallel=True, cache=True)
def _erode(img, t, mask):
    """R(y, x) = min_u [I((y, x) + u) - T(u)] where mask; POS elsewhere."""
    ny, nx = img.shape
    ky, kx = t.shape
    hy, hx = ky // 2, kx // 2
    out = np.full((ny, nx), POS, dtype=np.int64)
    for y in numba.prange(ny):
        for x in range(nx):
            if not mask[y, x]:
                continue
            best = POS
            for i in range(ky):
                yy = y + (i - hy)
                if yy < 0 or yy >= ny:
                    continue
                for j in range(kx):
                    xx = x + (j - hx)
                    if xx < 0 or xx >= nx:
                        continue
                    v = img[yy, xx] - t[i, j]
                    if v < best:
                        best = v
            out[y, x] = best
    return out


def dilate_int(surface: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """Integer grey dilation (imaging) of a quantised surface by a quantised tip."""
    s = np.ascontiguousarray(surface, dtype=np.int64)
    return _dilate(s, np.ascontiguousarray(tip, dtype=np.int64), np.ones(s.shape[0], np.bool_))


def erode_int(image: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """Integer grey erosion (surface reconstruction) of a quantised image."""
    i = np.ascontiguousarray(image, dtype=np.int64)
    return _erode(i, np.ascontiguousarray(tip, dtype=np.int64), np.ones(i.shape, np.bool_))


def opening_int(image: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """Integer grey opening dilate(erode(I, T), T); never exceeds I."""
    return dilate_int(erode_int(image, tip), tip)


def _float_op(op, a: np.ndarray, tip: np.ndarray, step: float | None) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    step = default_step(a) if step is None else float(step)
    base = a.min()
    out = op(quantise_image(a, step), np.round(np.asarray(tip, np.float64) / step).astype(np.int64))
    return out * step + base


def dilate(surface: np.ndarray, tip: np.ndarray, step: float | None = None) -> np.ndarray:
    """Imaging I = S (+) T in surface units, via integer heights of size `step`."""
    return _float_op(dilate_int, surface, tip, step)


def erode(image: np.ndarray, tip: np.ndarray, step: float | None = None) -> np.ndarray:
    """Reconstructed surface R = I (-) T (upper bound on S) in image units."""
    return _float_op(erode_int, image, tip, step)


def opening(image: np.ndarray, tip: np.ndarray, step: float | None = None) -> np.ndarray:
    """Opening (I (-) T) (+) T in image units; the part of I the tip explains."""
    return _float_op(opening_int, image, tip, step)


# --------------------------------------------------------------- tip estimate

@numba.njit(cache=True)
def _local_maxima(img, d, rows):
    """Villarrubia `useit`: strict-or-tied max of a (2d+1)^2 window, not flat."""
    ny, nx = img.shape
    mask = np.zeros((ny, nx), dtype=np.bool_)
    limit = (2 * d + 1) * (2 * d + 1) // 5
    for y in range(d, ny - d):
        if not rows[y]:
            continue
        for x in range(d, nx - d):
            c = img[y, x]
            ties = 0
            ok = True
            for yy in range(y - d, y + d + 1):
                for xx in range(x - d, x + d + 1):
                    v = img[yy, xx]
                    if v > c:
                        ok = False
                        break
                    if v == c:
                        ties += 1
                if not ok:
                    break
            if ok and ties <= limit:
                mask[y, x] = True
    return mask


@numba.njit(cache=True)
def _refine_point(img, tip, y, x, thr, best, vi, vj):
    """Tighten `best` with Villarrubia's bound at image point (y, x).

    Returns 1 if the bound is below the snapshot `tip` anywhere, else 0.
    """
    ny, nx = img.shape
    ky, kx = tip.shape
    hy, hx = ky // 2, kx // 2
    c = img[y, x]
    nv = 0
    for i in range(ky):
        sy = y - (i - hy)
        for j in range(kx):
            sx = x - (j - hx)
            if sy < 0 or sy >= ny or sx < 0 or sx >= nx:
                ok = True  # contact outside the image: cannot be ruled out
            else:
                ok = c - img[sy, sx] <= tip[i, j] + thr  # noise-tolerant
            if ok:
                vi[nv] = i
                vj[nv] = j
                nv += 1
    if nv == 0:
        return 0
    refined = 0
    for di in range(ky):
        for dj in range(kx):
            limit = best[di, dj] - thr  # a bound above this cannot help
            m = NEG
            useless = False
            for k in range(nv):
                yy = y + di - vi[k]
                xx = x + dj - vj[k]
                if yy < 0 or yy >= ny or xx < 0 or xx >= nx:
                    useless = True  # unknown image value: no constraint
                    break
                v = img[yy, xx] - c + tip[vi[k], vj[k]]
                if v >= limit:
                    useless = True
                    break
                if v > m:
                    m = v
            if useless:
                continue
            m += thr
            best[di, dj] = m
            if m < tip[di, dj]:
                refined = 1
    return refined


@numba.njit(parallel=True, cache=True)
def _refine_all(img, tip, cy, cx, thr, n_chunks):
    """One Jacobi sweep: min over all candidate bounds; returns (tip, n_refined)."""
    ky, kx = tip.shape
    n = cy.size
    bests = np.empty((n_chunks, ky, kx), dtype=np.int64)
    counts = np.zeros(n_chunks, dtype=np.int64)
    for c in numba.prange(n_chunks):
        best = tip.copy()
        vi = np.empty(ky * kx, dtype=np.int64)
        vj = np.empty(ky * kx, dtype=np.int64)
        lo = c * n // n_chunks
        hi = (c + 1) * n // n_chunks
        cnt = 0
        for k in range(lo, hi):
            cnt += _refine_point(img, tip, cy[k], cx[k], thr, best, vi, vj)
        bests[c] = best
        counts[c] = cnt
    out = tip.copy()
    for c in range(n_chunks):
        for i in range(ky):
            for j in range(kx):
                if bests[c, i, j] < out[i, j]:
                    out[i, j] = bests[c, i, j]
    return out, counts.sum()


def _row_mask(ny: int, row_range: tuple[int, int] | None) -> np.ndarray:
    rows = np.zeros(ny, dtype=np.bool_)
    y0, y1 = (0, ny) if row_range is None else row_range
    rows[max(int(y0), 0):min(int(y1), ny)] = True
    return rows


def _iterate(img, tip, thr, cy, cx, max_iter):
    """Refine against fixed candidates until no point refines."""
    total = 0
    if cy.size == 0:
        return tip, 0
    for _ in range(max_iter):
        tip, n = _refine_all(img, tip, cy, cx, thr, min(N_CHUNKS, cy.size))
        total += int(n)
        if n == 0:
            break
    return tip, total


def estimate_tip_int(img: np.ndarray, tip: np.ndarray, thr: int, partial: bool = True,
                     row_range: tuple[int, int] | None = None,
                     max_iter: int = 200) -> tuple[np.ndarray, int]:
    """Integer core of `estimate_tip`: quantised image, starting tip, threshold."""
    img = np.ascontiguousarray(img, dtype=np.int64)
    tip = np.ascontiguousarray(tip, dtype=np.int64).copy()
    ny, nx = img.shape
    ky, kx = tip.shape
    rows = _row_mask(ny, row_range)
    d = max(max(ky, kx) // 10, 1)
    cy, cx = np.nonzero(_local_maxima(img, d, rows))
    tip, total = _iterate(img, tip, np.int64(thr), cy.astype(np.int64), cx.astype(np.int64),
                          max_iter)
    if partial:
        return tip, total
    hy = ky // 2
    y0, y1 = np.flatnonzero(rows)[[0, -1]] if rows.any() else (0, -1)
    band = np.zeros((ny, nx), dtype=np.bool_)
    band[max(y0 - hy, 0):y1 + hy + 1] = True
    for _ in range(max_iter):
        ero = _erode(img, tip, band)
        opened = _dilate(ero, tip, rows)
        cand = (img - opened > thr) & rows[:, None]
        cy, cx = np.nonzero(cand)
        if cy.size == 0:
            break
        tip, n = _refine_all(img, tip, cy.astype(np.int64), cx.astype(np.int64),
                             np.int64(thr), min(N_CHUNKS, cy.size))
        total += int(n)
        if n == 0:
            break
    return tip, total


def estimate_tip(image: np.ndarray, tip_shape: int | tuple[int, int], thresh: float,
                 partial: bool = True, row_range: tuple[int, int] | None = None,
                 init_tip: np.ndarray | None = None, max_iter: int = 200,
                 height_step: float | None = None) -> tuple[np.ndarray, int]:
    """Blind tip estimate (outer bound) from one image.

    image: 2D heights [row, column]. tip_shape: odd side or (ky, kx).
    thresh: noise tolerance in image units (several noise sigma; larger is
    more robust and blunter). partial: local maxima only (fast) or all points.
    row_range: (y0, y1), use only candidate points on rows y0..y1-1; their
    neighbours outside the band are still read. Pass `image[a:b]` instead for
    strictly causal per-segment use. init_tip: continue from an earlier
    estimate (same shape, image units); default is a flat-topped zero tip.
    height_step: quantisation step; give one fixed value when comparing or
    chaining segments, default (max - min) / 10000 of this image.

    Returns (tip, n_refinements): tip in image units, apex at the centre = 0,
    on the quantisation grid; n_refinements counts point refinements.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("image must be a finite 2D array")
    ky, kx = _check_tip_shape(tip_shape)
    step = default_step(image) if height_step is None else float(height_step)
    if init_tip is None:
        tip0 = np.zeros((ky, kx), dtype=np.int64)
    else:
        if np.shape(init_tip) != (ky, kx):
            raise ValueError("init_tip shape must equal tip_shape")
        tip0 = quantise_tip(init_tip, step)
    thr = int(np.round(thresh / step))
    tip, n = estimate_tip_int(quantise_image(image, step), tip0, thr, partial, row_range,
                              max_iter)
    return tip * step, n


@numba.njit(parallel=True, cache=True)
def _contacts(img, tip, rec, thr):
    """Per image point: flat index of the unique touched surface pixel, or -1."""
    ny, nx = img.shape
    ky, kx = tip.shape
    hy, hx = ky // 2, kx // 2
    out = np.full((ny, nx), -1, dtype=np.int64)
    for y in numba.prange(hy, ny - hy):
        for x in range(hx, nx - hx):
            c = img[y, x]
            count = 0
            where = -1
            for i in range(ky):
                sy = y - (i - hy)
                for j in range(kx):
                    sx = x - (j - hx)
                    if c - (rec[sy, sx] + tip[i, j]) <= thr:
                        count += 1
                        where = sy * nx + sx
                        if count > 1:
                            break
                if count > 1:
                    break
            if count == 1:
                out[y, x] = where
    return out


def certainty_map(image: np.ndarray, tip: np.ndarray, thresh: float = 0.0,
                  height_step: float | None = None) -> np.ndarray:
    """Boolean map of surface pixels certified by a unique tip contact.

    A surface pixel is certain if some image point (whole tip window inside
    the image) touches the reconstructed surface R = I (-) T at exactly one
    tip offset, counting offsets with gap I - (R + T) <= thresh as touching.
    Empty map = the image holds nothing that pins the surface ("nothing to see").
    """
    image = np.asarray(image, dtype=np.float64)
    step = default_step(image) if height_step is None else float(height_step)
    img = quantise_image(image, step)
    t = quantise_tip(tip, step)
    rec = erode_int(img, t)
    where = _contacts(img, t, rec, np.int64(np.round(thresh / step)))
    cmap = np.zeros(img.size, dtype=np.bool_)
    cmap[where[where >= 0]] = True
    return cmap.reshape(img.shape)


# ----------------------------------------------------------------- self-check

def _cone_sphere(radius: float, pitch: float, half: int, half_angle_deg: float = 15.0,
                 du: float = 0.0, dv: float = 0.0) -> np.ndarray:
    """Sphere-capped cone kernel (Auburn `_depth` formula), apex offset (du, dv) px."""
    a = np.radians(half_angle_deg)
    tangent = radius * np.cos(a)
    ax = np.arange(-half, half + 1) * pitch
    r = np.hypot(ax[None, :] - du * pitch, ax[:, None] - dv * pitch)
    cap = radius - np.sqrt(radius ** 2 - np.minimum(r, tangent) ** 2)
    return -(cap + np.maximum(r - tangent, 0.0) / np.tan(a))


def _surface(rng: np.random.Generator, n: int, n_spikes: int, spike_h: float) -> np.ndarray:
    """Rough plane (0.3 nm rms) plus a few 1-px spikes and narrow ridges."""
    s = rng.normal(0.0, 0.3, (n, n))
    ys, xs = rng.integers(0, n, n_spikes), rng.integers(0, n, n_spikes)
    s[ys, xs] += spike_h * rng.uniform(0.8, 1.0, n_spikes)
    for _ in range(max(n_spikes // 10, 1)):  # thin ridges
        y, x0 = rng.integers(0, n), rng.integers(0, n - 40)
        s[y, x0:x0 + 30] = np.maximum(s[y, x0:x0 + 30], 0.5 * spike_h)
    return s


def _image(surface: np.ndarray, tip: np.ndarray, noise: float,
           rng: np.random.Generator) -> np.ndarray:
    step = 1e-3
    return dilate(surface, tip, step) + rng.normal(0.0, noise, surface.shape)


def _self_check() -> None:
    from scipy import ndimage

    rng = np.random.default_rng(1)
    print(f"numba {numba.__version__}, threads {numba.get_num_threads()}")

    # (a) dilation vs scipy on random ints ---------------------------------
    s = rng.integers(-500, 500, (60, 70)).astype(np.int64)
    t = -rng.integers(0, 300, (7, 9)).astype(np.int64)
    t[3, 4] = 0
    ours = dilate_int(s, t)
    # scipy's grey_dilation reflects `structure` itself (it is a max-plus
    # correlation with the reflected element), so I = S (+) T is
    # grey_dilation(S, structure=T); passing T[::-1, ::-1] would double-reflect.
    ref = ndimage.grey_dilation(s, structure=t, mode="constant", cval=-10 ** 9)
    assert np.array_equal(ours, ref), "dilation != scipy grey_dilation"
    corr = np.full_like(s, -10 ** 9)  # explicit max-plus correlation with reflected T
    tr = t[::-1, ::-1]
    pad = np.pad(s, ((3, 3), (4, 4)), constant_values=-10 ** 9)
    for i in range(7):
        for j in range(9):
            corr = np.maximum(corr, pad[i:i + 60, j:j + 70] + tr[i, j])
    assert np.array_equal(ours, corr), "dilation != correlation with reflected element"
    ero = erode_int(s, t)
    ref_e = ndimage.grey_erosion(s, structure=t, mode="constant", cval=10 ** 9)
    assert np.array_equal(ero, ref_e), "erosion != scipy grey_erosion"
    assert (opening_int(s, t) <= s).all()
    print("(a) dilation == scipy grey_dilation(structure=T) == max-plus correlation with "
          "reflected T; erosion == grey_erosion(structure=T); exact: OK")

    # (b) synthetic recovery ------------------------------------------------
    pitch, half, noise, thresh = 1.0, 7, 0.05, 0.3  # thresh = 6 sigma: less carves (full mode)
    cases = {
        "cone R=2nm": _cone_sphere(2.0, pitch, half),
        "paraboloid R=4nm": -(np.hypot(*np.meshgrid(np.arange(-half, half + 1),
                                                     np.arange(-half, half + 1))) ** 2) / 8.0,
        "double tip": np.maximum(_cone_sphere(2.0, pitch, half),
                                 _cone_sphere(2.0, pitch, half, du=4, dv=-3) - 2.0),
    }
    spike_h = 30.0
    for name, true in cases.items():
        surf = _surface(np.random.default_rng(2), 256, 60, spike_h)
        img = _image(surf, true, noise, np.random.default_rng(3))
        step = default_step(img)
        for partial in (True, False):
            est, n = estimate_tip(img, true.shape, thresh, partial=partial)
            low = est < true - thresh - 2 * step
            seen = true > -0.6 * spike_h  # deeper tip points are never touched
            rms = float(np.sqrt(np.mean((est - true)[seen] ** 2)))
            err_max = float(np.max(np.abs(est - true)[seen]))
            print(f"(b) {name:17s} {'partial' if partial else 'full   '}: refinements {n:5d}, "
                  f"RMS err {rms:.3f} nm ({rms / pitch:.3f} px-units), max {err_max:.3f} nm, "
                  f"below true-thresh: {int(low.sum())}")
            assert not low.any(), "estimate is not an outer bound"
            assert rms < 1.5, "estimate too far from the true tip"
            if name == "double tip":
                lobe = est[half - 3, half + 4]
                single = _cone_sphere(2.0, pitch, half)[half - 3, half + 4]
                print(f"    second lobe at (u=+4, v=-3): est {lobe:.2f} nm, true -2.00, "
                      f"single-tip value {single:.2f}")
                assert abs(lobe + 2.0) < 0.5 + thresh, "second lobe not recovered"

    # (c) determinism -----------------------------------------------------
    surf = _surface(np.random.default_rng(4), 256, 60, spike_h)
    img = _image(surf, cases["double tip"], noise, np.random.default_rng(5))
    default_threads = numba.get_num_threads()
    runs = [estimate_tip(img, 15, thresh, partial=p) for p in (True, False)]
    again = [estimate_tip(img, 15, thresh, partial=p) for p in (True, False)]
    numba.set_num_threads(1)
    single = [estimate_tip(img, 15, thresh, partial=p) for p in (True, False)]
    cm1 = certainty_map(img, runs[1][0], thresh)
    numba.set_num_threads(default_threads)
    cm0 = certainty_map(img, runs[1][0], thresh)
    for a, b, c in zip(runs, again, single):
        assert np.array_equal(a[0], b[0]) and a[1] == b[1]
        assert np.array_equal(a[0], c[0]) and a[1] == c[1]
    assert np.array_equal(cm0, cm1)
    print(f"(c) bit-identical: 2 runs and threads 1 vs {default_threads} (tip, count, cmap): OK")

    # (e) certainty map -----------------------------------------------------
    tip_est = runs[1][0]
    cm_feat = certainty_map(img, tip_est, thresh)
    flat = np.random.default_rng(6).normal(0.0, noise, (256, 256))
    cm_flat = certainty_map(flat, tip_est, thresh)
    print(f"(e) certainty map: featured {cm_feat.mean() * 100:.2f} % of pixels "
          f"({int(cm_feat.sum())}), flat+noise {cm_flat.mean() * 100:.3f} % ({int(cm_flat.sum())})")
    assert cm_feat.sum() > 0 and cm_flat.mean() < 0.01

    # (d) timing ------------------------------------------------------------
    for n in (256, 1024):
        for k in (15, 31):
            h = k // 2
            surf = _surface(np.random.default_rng(7), n, n * n // 1000, 40.0 if k == 15 else 80.0)
            img = _image(surf, _cone_sphere(2.0, pitch, h), noise, np.random.default_rng(8))
            out = []
            for partial in (True, False):
                t0 = time.perf_counter()
                _, cnt = estimate_tip(img, k, thresh, partial=partial)
                out.append(f"{'partial' if partial else 'full'} {time.perf_counter() - t0:7.2f} s "
                           f"({cnt} ref.)")
            t0 = time.perf_counter()
            certainty_map(img, _cone_sphere(2.0, pitch, h), thresh)
            out.append(f"cmap {time.perf_counter() - t0:5.2f} s")
            print(f"(d) {n:4d}^2, {k}x{k}: " + ", ".join(out))
    print("all checks passed")


if __name__ == "__main__":
    _self_check()
