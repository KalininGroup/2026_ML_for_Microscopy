"""Line-jump and line-wander levelling of scan images: `level_line_jumps`.

Origin: a small part of a larger project of one of the authors, copied on 2026-12-15 and cleared by the authors for
publication with this repository on 2026-12-16.

Changed against the copy: OpenCV's Gaussian blur replaced by scipy (same sigma, same border rule; OpenCV is not in
our env), LINE_CORR = -1 instead of 0.2 (correct every line, the sender's advice for wandering offsets), self-check.

Idea: the offset between neighbouring lines is the mean of the dominant cluster of their per-column differences, so
structure covering less than half a line hardly counts; a step that leaves part of the width at zero is kept as
structure. Limits: structure that runs along the lines over the full width is removed; so is the part of the
roughness that shifts a whole line; a plane is removed too. One scan line per row, any height unit.

Self-check, from the repo root: `conda run -n microhack python -m copilot.quality.line_level`.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import ndimage

MAD_K = 1.4826
VALID_LINE_FRAC = 0.5
K_JUMP = 6.0          # jump = line difference above this many robust spreads
T_PARTIAL = 8.0       # change-point significance (step / its standard error)
PARTIAL_RATIO = (0.4, 2.5)  # partial step vs the corrected jump next to it
MIN_SEG_FRAC = 0.02   # shortest partial segment, share of the line (>= 3 px)
RAIL_MIN = 16         # an extreme value this often (and >= RAIL_FRAC) is a rail
RAIL_FRAC = 1e-3
GAP = 1               # line pairs up to GAP valid lines apart constrain the offsets
GAP_DENSE = 8         # ... and up to GAP_DENSE inside a disturbed stretch
GAP_POWER = 2.0       # weight of a pair g lines apart: g ** -GAP_POWER
BAND_MAX = 40         # direct comparison across a band at most this many lines long
CLUSTER_GAP = 6       # jumps this close (lines) form one disturbed stretch
CLUSTER_W = 10.0      # weight of the direct comparison across a stretch
WIDTH_BLOCKS = 16     # column blocks of the width test (8 below 128 columns)
WIDTH_ZERO_MAX = 0.1  # more than this share of the width clearly at 0: structure
WIDTH_PRESENT = 0.8   # a jump must match on at least this share of the width
BAND_RATIO = 2.0      # band = jump + next opposite jump within this size ratio
LINE_RATIO = 2.0      # line regime from spread_y / spread_x >= this
LINE_CORR = -1.0      # ... and lag-1 correlation of the line differences >= this (original: 0.2)
STRUCT_K = 3.0        # line regime: steps above this many spreads get the width test
NOISE_RHO = 0.5       # noise guard: median adjacent-line correlation below this
TAIL_MAX = 0.02       # ... and more than this share of differences in 3..k spreads
HUBER = 1.5
ANCHOR_SUBST = True
FLOOR = 1.0           # noise scale >= FLOOR x the in-line standard error


def _rmad(x: np.ndarray) -> float:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(MAD_K * np.median(np.abs(x - np.median(x))))


def _nanmedian(x: np.ndarray, axis: int) -> np.ndarray:
    """nanmedian, through the faster np.median when there is no NaN."""
    return np.nanmedian(x, axis) if np.isnan(x).any() else np.median(x, axis)


def rail_mask(img: np.ndarray) -> np.ndarray:
    """Saturated pixels: the exact finite max or min when it occurs often."""
    a = np.asarray(img, np.float64)
    out = np.zeros(a.shape, bool)
    f = np.isfinite(a)
    n = int(f.sum())
    if n == 0:
        return out
    v = a[f]
    for e in (v.max(), v.min()):
        m = f & (a == e)
        c = int(m.sum())
        if c >= RAIL_MIN and c >= RAIL_FRAC * n:
            out |= m
    return out


def smooth_image(arr, sigma: float) -> np.ndarray:
    """NaN-aware Gaussian blur (normalized convolution); NaN stays NaN."""
    if sigma <= 0:
        return arr
    arr = np.asarray(arr, dtype=np.float64)
    mask = np.isfinite(arr)
    blur = ndimage.gaussian_filter(np.where(mask, arr, 0.0), sigma, mode="mirror")
    norm = ndimage.gaussian_filter(mask.astype(np.float64), sigma, mode="mirror")
    out = np.full(arr.shape, np.nan)
    ok = mask & (norm > 1e-6)
    out[ok] = blur[ok] / norm[ok]
    return out


def _plane(img: np.ndarray, x: bool = True) -> np.ndarray | None:
    """Plane of the median gradient of the smoothed image (None: no plane)."""
    img = np.asarray(img, np.float64)
    if img.ndim != 2 or min(img.shape) < 2:
        return None
    sm = smooth_image(img, 5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        gy, gx = np.gradient(sm)
        m_gx, m_gy = np.nanmedian(gx), np.nanmedian(gy)
    if not (np.isfinite(m_gx) and np.isfinite(m_gy)):
        return None
    xs, ys = np.meshgrid(np.arange(img.shape[1]), np.arange(img.shape[0]))
    return (xs * m_gx if x else 0.0) + ys * m_gy


def gradient_plane(img: np.ndarray, x: bool = True) -> np.ndarray:
    """Subtract that plane; x=False: only the slow-axis slope."""
    img = np.asarray(img, np.float64)
    p = _plane(img, x)
    return img if p is None else img - p


def dmean(D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row of D: mean of the dominant cluster (median, then the mean of
    the values within 2.5 robust sigma, twice) and its standard error."""
    D = np.atleast_2d(np.asarray(D, np.float64))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = _nanmedian(D, 1)
        s = np.zeros_like(m)
        c = np.zeros(D.shape[0])
        for _ in range(2):
            dev = np.abs(D - m[:, None])
            s = MAD_K * _nanmedian(dev, 1)
            z = ~(s > 0)
            if z.any():                     # >= half the values identical
                s[z] = np.nanmean(dev[z], 1)
            keep = dev <= 2.5 * np.nan_to_num(s)[:, None]
            c = keep.sum(1)
            m = np.where(c > 0, np.where(keep, D, 0.0).sum(1) / np.maximum(c, 1), m)
        se = np.where(c > 0, np.nan_to_num(s) / np.sqrt(np.maximum(c, 1)), np.nan)
    return m, se


def _blocks(D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column-block medians and their standard errors, (rows, blocks)."""
    D = np.atleast_2d(D)
    nb = WIDTH_BLOCKS if D.shape[1] >= 128 else 8
    b = np.full((D.shape[0], nb), np.nan)
    se = np.full((D.shape[0], nb), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for q, cols in enumerate(np.array_split(np.arange(D.shape[1]), nb)):
            X = D[:, cols]
            n = np.isfinite(X).sum(1)
            med = _nanmedian(X, 1)
            sd = MAD_K * _nanmedian(np.abs(X - med[:, None]), 1)
            sd = np.where(sd > 0, sd, np.nanstd(X, 1))
            ok = n >= 3
            b[ok, q] = med[ok]
            se[ok, q] = 1.2533 * sd[ok] / np.sqrt(n[ok])
    return b, se


def zero_width(D: np.ndarray, J: np.ndarray, m0: np.ndarray | float = 0.0,
               floor: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Width test per row of D (a line difference) with jump J against the
    no-jump level m0. Returns (share of blocks clearly at m0, share of blocks
    matching the jump, mean level of the zero blocks or NaN)."""
    b, se = _blocks(D)
    se = np.maximum(se, floor)
    J = np.asarray(J, np.float64)[:, None]
    m0 = np.broadcast_to(np.asarray(m0, np.float64), J.shape[:1])[:, None]
    ok = np.isfinite(b) & np.isfinite(se)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        zero = ok & (np.abs(b - m0) <= 3 * se) & (np.abs(b - J) > 3 * se)
        hit = ok & (np.abs(b - J) <= np.maximum(0.5 * np.abs(J - m0), 3 * se))
        nok = np.maximum(ok.sum(1), 1)
        frac = np.where(ok.any(1), zero.sum(1) / nok, 0.0)
        pres = np.where(ok.any(1), hit.sum(1) / nok, 1.0)
        lvl = np.where(zero.any(1), np.nanmean(np.where(zero, b, np.nan), 1), np.nan)
    return frac, pres, lvl


def across(zf: np.ndarray, pres: np.ndarray) -> np.ndarray:
    """Strict width test: nothing clearly at zero, jump present across the line."""
    return (zf <= WIDTH_ZERO_MAX) & (pres >= WIDTH_PRESENT)


def _solve(n: int, s: np.ndarray, t: np.ndarray, c: np.ndarray, w0: np.ndarray,
           scale: float) -> np.ndarray:
    """Robust least squares u[t] - u[s] = c (Huber IRLS), u[0] = 0."""
    u = np.zeros(n)
    if n < 2 or s.size == 0:
        return u
    w = w0.copy()
    for _ in range(8):
        A = np.zeros((n, n))
        rhs = np.zeros(n)
        np.add.at(A, (s, s), w)
        np.add.at(A, (t, t), w)
        np.add.at(A, (s, t), -w)
        np.add.at(A, (t, s), -w)
        np.add.at(rhs, t, w * c)
        np.add.at(rhs, s, -w * c)
        A[0, :] = 0.0
        A[0, 0] = 1.0
        rhs[0] = 0.0
        A += np.eye(n) * 1e-9 * (np.trace(A) / n)
        u_new = np.linalg.solve(A, rhs)
        r = c - (u_new[t] - u_new[s])
        sc = max(MAD_K * float(np.median(np.abs(r))), scale)
        w = w0 * np.minimum(1.0, HUBER * sc / np.maximum(np.abs(r), 1e-300))
        if np.allclose(u_new, u, atol=1e-6 * scale, rtol=0):
            u = u_new
            break
        u = u_new
    return u


def _constraints(P: np.ndarray, rows: np.ndarray, unit: np.ndarray, slope: float,
                 extra: list[tuple[int, int, float]], kept: dict[int, float],
                 floor: float = 0.0, dense: np.ndarray | None = None
                 ) -> tuple[np.ndarray, ...]:
    """Constraint rows (unit_s, unit_t, value, weight): differences of line
    pairs joining two units, plus `extra` direct comparisons, minus the slope.
    `kept` (position j -> zero level of pair j, j+1): structure boundaries;
    pairs spanning one are dropped, the boundary gets its zero level."""
    S, T, C, Wt = [], [], [], []
    kb = np.zeros(rows.size + 1, int)
    for j in kept:
        kb[j + 1] += 1
    kc = np.cumsum(kb)                  # kept boundaries before position p
    gmax = GAP_DENSE if dense is not None and dense.any() else GAP
    for g in range(1, min(gmax, rows.size - 1) + 1):
        a, b = unit[:-g], unit[g:]
        use = (a != b) & (kc[g:rows.size] == kc[:rows.size - g])
        if g > GAP:                     # longer pairs only inside a cluster
            use &= dense[:-g] & dense[g:]
        if not use.any():
            continue
        p = np.flatnonzero(use)
        v, _ = dmean(P[rows[p + g]] - P[rows[p]])
        S.append(a[p]); T.append(b[p])
        C.append(np.nan_to_num(v - slope * (rows[p + g] - rows[p])))
        Wt.append(np.full(p.size, float(g) ** -GAP_POWER))
    for p, q, wx in extra:
        if unit[p] == unit[q] or rows[q] - rows[p] > BAND_MAX:
            continue
        D = (P[rows[q]] - P[rows[p]])[None]
        v, _ = dmean(D)
        zf, _, lvl = zero_width(D, v, slope * (rows[q] - rows[p]), floor)
        if ANCHOR_SUBST and zf[0] > WIDTH_ZERO_MAX and np.isfinite(lvl[0]):
            v = lvl                     # structure across the stretch: its zero level
        if np.isfinite(v[0]):
            S.append(np.array([unit[p]])); T.append(np.array([unit[q]]))
            C.append(np.array([float(v[0]) - slope * (rows[q] - rows[p])]))
            Wt.append(np.full(1, wx))
    for j, lvl in kept.items():
        if unit[j] != unit[j + 1]:
            S.append(np.array([unit[j]])); T.append(np.array([unit[j + 1]]))
            C.append(np.array([lvl - slope * (rows[j + 1] - rows[j])]))
            Wt.append(np.ones(1))
    if not S:
        z = np.zeros(0, int)
        return z, z, np.zeros(0), np.zeros(0)
    s, t, c = np.concatenate(S), np.concatenate(T), np.concatenate(C)
    return s, t, c, np.concatenate(Wt)


def line_correlation(P: np.ndarray) -> float:
    """Median Pearson correlation of two adjacent lines."""
    A, B = P[:-1], P[1:]
    m = np.isfinite(A) & np.isfinite(B)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        A = np.where(m, A, np.nan)
        B = np.where(m, B, np.nan)
        A = A - np.nanmean(A, 1, keepdims=True)
        B = B - np.nanmean(B, 1, keepdims=True)
        c = np.nansum(A * B, 1) / np.sqrt(np.nansum(A * A, 1) * np.nansum(B * B, 1))
        r = float(np.nanmedian(c[m.sum(1) >= 8])) if (m.sum(1) >= 8).any() else float("nan")
    return r if np.isfinite(r) else 1.0


def _partial_step(s: np.ndarray, min_seg: int) -> tuple[int, float, float, float] | None:
    """Best single change point of s: (column, level left, level right, t)."""
    ok = np.isfinite(s)
    if ok.sum() < 2 * min_seg + 2:
        return None
    x = np.flatnonzero(ok)
    v = s[ok]
    lo, hi = np.percentile(v, [1, 99])
    vc = np.clip(v, lo, hi)
    n = v.size
    cs = np.cumsum(vc - vc.mean())
    j = np.arange(1, n)
    stat = np.abs(cs[:-1]) / np.sqrt(j * (n - j) / n)
    stat[: min_seg - 1] = 0
    stat[n - min_seg:] = 0
    jbest = int(np.argmax(stat)) + 1            # first index of the right part
    if stat[jbest - 1] <= 0:
        return None
    a, b = float(np.median(v[:jbest])), float(np.median(v[jbest:]))
    sig = _rmad(np.concatenate([v[:jbest] - a, v[jbest:] - b]))
    if not sig > 0:
        return None
    se = 1.2533 * sig * math.sqrt(1 / jbest + 1 / (n - jbest))
    return int(x[jbest]), a, b, abs(b - a) / se


def level_line_jumps(raw: np.ndarray, k: float = K_JUMP, partial: bool = True,
                     time_order: tuple[bool, bool] | None = None,
                     t_partial: float = T_PARTIAL, replane: bool = True,
                     width: bool = True, bands: bool = False,
                     line_regime: bool = True, noise_guard: bool = True,
                     ) -> tuple[np.ndarray, dict]:
    """Plane + line-wise correction + slow-axis plane: (levelled, info).

    time_order = (x_forward, y_down) restricts a partial segment to the part
    of its line next to the jump in time; None allows either end.
    info: lines, jumps (row, height), segment_list (row, col, side, height),
    kept_width (rows kept as structure), ratio, corr, line_share (0 = line
    regime off), rho, guard, rails, offset (per row, before the last plane).
    """
    a = np.asarray(raw, np.float64)
    info: dict = {"lines": 0, "segments": 0, "spread": float("nan"),
                  "jumps": [], "segment_list": [], "kept_width": [], "bands": 0,
                  "ratio": float("nan"), "line_share": 0.0, "rho": float("nan"),
                  "guard": False, "rails": 0, "offset": None,
                  "clusters": 0, "tail": float("nan"),
                  "corr": float("nan"), "kept_line": 0}
    if a.ndim != 2 or a.shape[0] < 4 or a.shape[1] < 8:
        return gradient_plane(a), info
    rail = rail_mask(a)
    info["rails"] = int(rail.sum())
    W = np.where(rail, np.nan, a)
    pl = _plane(W)
    if pl is None:
        return a, info
    P = W - pl
    out = a - pl
    ny, nx = P.shape
    valid = np.isfinite(P).mean(1) >= VALID_LINE_FRAC
    idx = np.flatnonzero(valid)
    if idx.size < 4:
        return out, info
    gaps = np.diff(idx)
    d, se = dmean(P[idx[1:]] - P[idx[:-1]])
    d = np.nan_to_num(d)
    slope = float(np.median(d / gaps))
    dd = d - slope * gaps
    spread = _rmad(dd)
    floor = FLOOR * float(np.nanmedian(se)) if np.isfinite(se).any() else 0.0
    spread = max(spread if np.isfinite(spread) else 0.0, floor)
    if not spread > 0:
        spread = float(np.std(dd)) or 1e-30
    info["spread"] = spread
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dx, _ = dmean((P[idx][:, 1:] - P[idx][:, :-1]).T)
    sx = _rmad(dx)
    ratio = spread / sx if sx > 0 else float("inf")
    info["ratio"] = float(ratio)
    info["rho"] = rho = line_correlation(P[idx])
    z = np.abs(dd) / spread
    info["tail"] = tail = float(np.mean((z > 3) & (z <= k)))
    noisy = noise_guard and rho < NOISE_RHO
    if noisy and tail > TAIL_MAX:
        info["guard"] = True
        info["offset"] = np.zeros(ny)
        return out, info

    # jumps: standout differences that pass the width test
    cand = np.flatnonzero(np.abs(dd) > k * spread)
    bfloor = 0.0
    if width:       # block-to-block scatter of the ordinary line differences
        ordi = np.flatnonzero(np.abs(dd) <= 3 * spread)
        if ordi.size:
            bb, _ = _blocks(P[idx[ordi + 1]] - P[idx[ordi]])
            bfloor = _rmad((bb - d[ordi, None]).ravel())
            bfloor = bfloor if np.isfinite(bfloor) else 0.0
    info["block_floor"] = bfloor
    big = np.zeros(dd.size, bool)
    kept: dict[int, float] = {}
    if cand.size:
        D = P[idx[cand + 1]] - P[idx[cand]]
        zf, pr, zl = zero_width(D, d[cand], slope * gaps[cand], bfloor)
        ok = zf <= WIDTH_ZERO_MAX if width else np.ones(cand.size, bool)
        for q in np.flatnonzero(~ok):       # mid-line tip change: two-line span
            j = int(cand[q])
            for p0, p1 in ((j - 1, j + 1), (j, j + 2)):
                if p0 < 0 or p1 >= idx.size:
                    continue
                D2 = P[idx[p1]] - P[idx[p0]]
                m2 = slope * (idx[p1] - idx[p0])
                v2, _ = dmean(D2[None])
                z2, p2, _ = zero_width(D2[None], v2, m2, bfloor)
                if abs(v2[0] - m2) > k * spread and across(z2, p2)[0]:
                    ok[q] = True
                    break
        big[cand[ok]] = True
        info["kept_width"] = [int(idx[j + 1]) for j in cand[~ok]]
        kept = {int(j): float(np.nan_to_num(zl[q], nan=slope * gaps[j]))
                for q, j in enumerate(cand) if not ok[q]}
    jumps = np.flatnonzero(big)
    info["lines"] = int(jumps.size)
    info["jumps"] = [(int(idx[j + 1]), float(dd[j])) for j in jumps]

    # bands: a jump and the next opposite one of similar size
    extra: list[tuple[int, int, float]] = []
    if bands:
        used: set[int] = set()
        for q, j in enumerate(jumps):
            if j in used:
                continue
            for j2 in jumps[q + 1:]:
                if j2 in used or np.sign(dd[j2]) == np.sign(dd[j]):
                    continue
                r = abs(dd[j2]) / abs(dd[j])
                if 1 / BAND_RATIO <= r <= BAND_RATIO:
                    extra.append((int(j), int(j2 + 1), 1.0))
                    used.update((int(j), int(j2)))
                break           # only the next opposite jump
        info["bands"] = len(extra)
    # clusters: jumps closer than CLUSTER_GAP lines; compare the clean lines
    # around the stretch directly
    dense = np.zeros(idx.size, bool)
    if jumps.size:
        start = prev = int(jumps[0])
        groups = []
        for j in jumps[1:]:
            if idx[j] - idx[prev] <= CLUSTER_GAP:
                prev = int(j)
                continue
            groups.append((start, prev))
            start = prev = int(j)
        groups.append((start, prev))
        for a0, b0 in groups:
            if b0 > a0:                 # two or more jumps; 2 lines margin
                p0, p1 = max(0, a0 - 2), min(idx.size - 1, b0 + 3)
                extra.append((p0, p1, CLUSTER_W))
                dense[p0:p1 + 1] = True
        info["clusters"] = sum(b0 > a0 for a0, b0 in groups)

    seg = np.concatenate([[0], np.cumsum(big)])     # segment per valid position
    off_v = np.zeros(idx.size)
    if jumps.size:
        s, t, c, w = _constraints(P, idx, seg, slope, extra, kept, bfloor, dense)
        u = _solve(int(seg[-1]) + 1, s, t, c, w, spread)
        off_v = u[seg]
    share = 0.0
    clip = np.clip(dd, -3 * spread, 3 * spread)
    corr = float(np.corrcoef(clip[1:], clip[:-1])[0, 1]) if clip.size > 3 and clip.std() > 0 else 0.0
    info["corr"] = corr = corr if np.isfinite(corr) else 0.0
    if line_regime and not noisy and ratio >= LINE_RATIO and corr >= LINE_CORR:
        share = 1.0 - 1.0 / ratio ** 2
        # structure protection for every clear step, not only jump candidates
        kept_l = dict(kept)
        sc = np.flatnonzero((np.abs(dd) > STRUCT_K * spread) & ~big)
        if sc.size and width:
            zf2, _, zl2 = zero_width(P[idx[sc + 1]] - P[idx[sc]], d[sc], slope * gaps[sc], bfloor)
            for q, j in enumerate(sc):
                if zf2[q] > WIDTH_ZERO_MAX and np.isfinite(zl2[q]):
                    kept_l.setdefault(int(j), float(zl2[q]))
        info["kept_line"] = len(kept_l) - len(kept)
        pos = np.arange(idx.size)
        s, t, c, w = _constraints(P, idx, pos, 0.0, extra, kept_l, bfloor, dense)
        full = _solve(idx.size, s, t, c, w, spread)
        full -= np.median(full - off_v)
        off_v = off_v + share * (full - off_v)
    info["line_share"] = float(share)
    off_v -= np.median(off_v)
    pos = np.searchsorted(idx, np.arange(ny), side="right") - 1   # last valid <= row
    off = np.where(pos >= 0, off_v[np.maximum(pos, 0)], off_v[0])
    if not (jumps.size or share):
        info["offset"] = np.zeros(ny)
        return out, info
    Q = P - off[:, None]
    out = out - off[:, None]

    if partial and jumps.size:
        min_seg = max(3, int(round(MIN_SEG_FRAC * nx)))
        found: dict[int, tuple[int, float, float]] = {}
        for j in jumps:
            if j in found or j + 1 in found:
                continue
            jump = abs(float(dd[j]))
            best = None
            for side, p in (("before", j), ("after", j + 1)):
                if not 0 < p < idx.size - 1:
                    continue
                sprof = Q[idx[p]] - 0.5 * (Q[idx[p - 1]] + Q[idx[p + 1]])
                got = _partial_step(sprof, min_seg)
                if got is None:
                    continue
                col, la, lb, tt = got
                step = abs(lb - la)
                if tt < t_partial or step <= k * spread:
                    continue
                if not PARTIAL_RATIO[0] * jump <= step <= PARTIAL_RATIO[1] * jump:
                    continue
                if time_order is not None and min(abs(la), abs(lb)) < 0.25 * step:
                    x_fwd, y_down = time_order
                    before_in_time = (side == "before") == y_down
                    want_right = before_in_time == x_fwd
                    if (abs(lb) > abs(la)) != want_right:
                        continue
                if best is None or step > best[0]:
                    best = (step, p, col)
            if best is not None:
                found[best[1]] = (best[2], 0.0, 0.0)
        for p, (col, _, _) in sorted(found.items()):
            r = int(idx[p])
            sprof = Q[r] - 0.5 * (Q[idx[p - 1]] + Q[idx[p + 1]])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                la, lb = np.nanmedian(sprof[:col]), np.nanmedian(sprof[col:])
            la, lb = float(np.nan_to_num(la)), float(np.nan_to_num(lb))
            for arr in (Q, out):
                arr[r, :col] -= la
                arr[r, col:] -= lb
            info["segment_list"].append(
                (r, int(col), "right" if abs(lb) > abs(la) else "left", lb - la))
        info["segments"] = len(info["segment_list"])
    info["offset"] = off
    if replane:     # the jumps biased only the slow-axis slope
        p2 = _plane(Q, x=False)
        if p2 is not None:
            out = out - p2
    return out, info


def _self_check() -> None:
    r = np.random.default_rng(0)
    t = ndimage.gaussian_filter(r.normal(size=(500, 500)), 5)
    t *= 0.2 / t.std()
    o = np.cumsum(r.normal(0, 0.02, 500))
    o[150:] += 0.8
    o[320:] -= 0.6
    out, info = level_line_jumps(t + o[:, None] + r.normal(0, 0.02, (500, 500)))
    e = (out - t).mean(1)
    x = np.arange(500)
    e -= np.polyval(np.polyfit(x, e, 1), x)
    print(f"jumps {info['jumps']}, line_share {info['line_share']:.2f}, line offsets left {e.std():.3f} nm rms")
    assert {150, 320} <= {row for row, _ in info["jumps"]}
    assert info["line_share"] > 0.8 and e.std() < 0.08
    print("all checks passed")


if __name__ == "__main__":
    _self_check()
