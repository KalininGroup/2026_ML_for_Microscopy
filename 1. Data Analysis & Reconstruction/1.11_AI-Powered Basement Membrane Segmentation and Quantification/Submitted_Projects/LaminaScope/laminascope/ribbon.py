"""The straightened ribbon: the image re-sampled along a path, and the two boundaries of the band in it.

Rows of a ribbon are positions along the membrane, columns are offsets across it (negative = left of the
direction of travel). In this space the basal lamina is a straight vertical band, which makes its two
boundaries easy to follow.

What is measured
----------------
In these TEM images the basal lamina is a mid-grey band. Where a cell sits on it, the band ends at a thin
dark line (the cell's plasma membrane). Where it faces connective tissue or a lumen, it ends at a step to
brighter ground. In SBF-SEM the band is darker than its surroundings and ends at a step on both sides. The
boundary finder therefore accepts either a dark line or an outward-brightening step, and follows it along
the ribbon with dynamic programming so that single noisy profiles cannot pull it away.

``thickness = right boundary - left boundary``. With two membranes this is the membrane-to-membrane distance
(lamina rara + lamina densa + lamina rara). It is an *apparent* thickness: an obliquely cut membrane looks
thicker than it is.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .config import Params
from .trace import Path

NONE, LINE, EDGE = 0, 1, 2


@dataclass
class Ribbon:
    path: Path
    px_nm: float
    t_nm: np.ndarray                       # (T,) offsets across the band
    raw: np.ndarray                        # (S, T) sampled grey values (NaN outside the image)
    smooth: np.ndarray                     # (S, T) smoothed copy used for measuring
    valid: np.ndarray                      # (S,) the whole profile lies inside the image
    left_nm: np.ndarray = None             # (S,) boundary offsets, NaN where not found
    right_nm: np.ndarray = None
    left_kind: np.ndarray = None           # (S,) NONE / LINE / EDGE
    right_kind: np.ndarray = None
    left_z: np.ndarray = None              # (S,) strength of the boundary in robust sigmas
    right_z: np.ndarray = None
    resolved: np.ndarray = None            # (S,) both boundaries found
    thickness_nm: np.ndarray = None        # (S,) NaN where not resolved
    interior: np.ndarray = None            # (S,) mean grey of the band
    rara_left_nm: np.ndarray = None        # (S,) NaN unless a lucent layer is resolved
    rara_right_nm: np.ndarray = None
    densa_nm: np.ndarray = None
    noise: float = 1.0                     # robust sigma of the line detector on this ribbon
    line_z: np.ndarray = None              # (S, T) dark-line detector in robust sigmas
    extra: dict = field(default_factory=dict)

    @property
    def dt_nm(self) -> float:
        return float(self.t_nm[1] - self.t_nm[0])

    @property
    def ds_nm(self) -> float:
        return self.path.step_nm

    def centre_nm(self) -> np.ndarray:
        """Offset of the middle of the band from the traced centre line."""
        return 0.5 * (self.left_nm + self.right_nm)


def ribbon_half_width(path: Path, p: Params) -> float:
    if p.ribbon_half_width_nm > 0:
        return p.ribbon_half_width_nm
    return float(np.clip(2.5 * np.median(path.half_width_nm) + 120.0, p.search_nm + 80.0, 600.0))


def sample_ribbon(image_f32: np.ndarray, path: Path, px_nm: float, half_nm: float, dt_nm: float | None = None):
    """Grey values along straight lines perpendicular to the path. Returns (t_nm, values[S, T])."""
    if dt_nm is None:
        dt_nm = float(np.clip(px_nm / 2.0, 1.5, 8.0))
    n = int(np.ceil(half_nm / dt_nm))
    t_nm = np.arange(-n, n + 1) * dt_nm
    off = t_nm / px_nm
    yy = path.yx[:, 0, None] + path.normal[:, 0, None] * off[None, :]
    xx = path.yx[:, 1, None] + path.normal[:, 1, None] * off[None, :]
    vals = ndi.map_coordinates(image_f32, [yy.ravel(), xx.ravel()], order=1, mode="constant", cval=np.nan)
    return t_nm, vals.reshape(yy.shape).astype(np.float32)


def _fill_nan(a: np.ndarray) -> np.ndarray:
    if not np.isnan(a).any():
        return a
    out = a.copy()
    bad = np.isnan(out)
    if bad.all():
        return np.zeros_like(out)
    idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return out[tuple(idx)]


def _mad_sigma(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 1.0
    med = np.median(a)
    return float(max(1.4826 * np.median(np.abs(a - med)), 1e-3))


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    """a shifted along the t axis so that out[:, j] = a[:, j + k] (edge values repeated)."""
    if k == 0:
        return a
    out = np.empty_like(a)
    if k > 0:
        out[:, :-k] = a[:, k:]
        out[:, -k:] = a[:, -1:]
    else:
        out[:, -k:] = a[:, :k]
        out[:, :-k] = a[:, :1]
    return out


def _viterbi(score: np.ndarray, max_jump: int, penalty: float) -> np.ndarray:
    """Column index per row that maximises the summed score with a cost on sideways jumps."""
    S, T = score.shape
    back = np.zeros((S, T), np.int16)
    acc = score[0].astype(np.float64).copy()
    cols = np.arange(T)
    for i in range(1, S):
        best = acc.copy()
        arg = cols.copy()
        for j in range(1, max_jump + 1):
            cand = acc[:-j] - penalty * j          # coming from column c - j
            m = cand > best[j:]
            best[j:][m] = cand[m]
            arg[j:][m] = cols[:-j][m]
            cand = acc[j:] - penalty * j           # coming from column c + j
            m = cand > best[:-j]
            best[:-j][m] = cand[m]
            arg[:-j][m] = cols[j:][m]
        back[i] = arg
        acc = best + score[i]
    out = np.zeros(S, np.int64)
    out[-1] = int(np.argmax(acc))
    for i in range(S - 1, 0, -1):
        out[i - 1] = back[i, out[i]]
    return out


def runs(flag: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) index pairs of the True runs in a 1-D boolean array."""
    flag = np.asarray(flag, bool)
    if flag.size == 0:
        return []
    d = np.diff(np.concatenate([[0], flag.view(np.int8), [0]]))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def _hysteresis(z: np.ndarray, high: float, low: float) -> np.ndarray:
    """True where z >= low, but only in runs that reach ``high`` somewhere (a faint stretch of a boundary
    counts when it continues a clear one)."""
    out = np.zeros(len(z), bool)
    for a, b in runs(z >= low):
        if (z[a:b] >= high).any():
            out[a:b] = True
    return out


def _tidy_resolved(ok: np.ndarray, ds_nm: float, min_run_nm: float, fill_nm: float) -> np.ndarray:
    ok = ok.copy()
    for a, b in runs(ok):
        if (b - a) * ds_nm < min_run_nm:
            ok[a:b] = False
    for a, b in runs(~ok):
        if a > 0 and b < len(ok) and (b - a) * ds_nm < fill_nm:
            ok[a:b] = True
    return ok


def _interp_over(values: np.ndarray, ok: np.ndarray) -> np.ndarray:
    out = values.astype(np.float64).copy()
    if ok.any() and not ok.all():
        idx = np.arange(len(out))
        out[~ok] = np.interp(idx[~ok], idx[ok], out[ok])
    return out


BETWEEN_LINES, DARK_BAND = "between_lines", "dark_band"


def find_boundaries(rb: Ribbon, p: Params, hint_half_nm: np.ndarray | None = None,
                    mode: str = BETWEEN_LINES) -> Ribbon:
    """Locate the two boundaries of the band at every position along the ribbon.

    ``between_lines``: the band is a grey strip; each side ends at a dark membrane line or, failing that,
    at a step to brighter ground (conventional TEM). ``dark_band``: the lamina itself is one dark band and
    is measured between its two flanks (SBF-SEM, low-magnification TEM).
    """
    path = rb.path
    S, T = rb.raw.shape
    dt, ds = rb.dt_nm, max(rb.ds_nm, 1e-6)
    t = rb.t_nm
    hw = np.asarray(hint_half_nm if hint_half_nm is not None else path.half_width_nm, np.float64)
    hw = np.clip(hw, 12.0, t[-1] * 0.6)
    rb.extra["mode"] = mode

    sm = rb.smooth
    tt = t[None, :]
    max_jump = max(1, int(np.ceil(1.2 * ds / dt)))
    rows = np.arange(S)

    def detectors(scale_nm):
        k = max(1, int(round(scale_nm / dt)))
        line = 0.5 * (_shift(sm, -k) + _shift(sm, k)) - sm      # > 0 on a dark line
        step = _shift(sm, k) - _shift(sm, -k)                   # > 0 where it gets brighter towards +t
        return line / _mad_sigma(line), step / _mad_sigma(step), _mad_sigma(line)

    def follow(feat, prior, allowed):
        # compress strong responses without flattening their peak, so the prior cannot slide the
        # boundary along a saturated plateau
        soft = np.maximum(feat, -2.0)
        soft = soft / (1.0 + np.abs(soft) / 12.0)
        score = np.where(allowed, soft * prior, -50.0)
        col = _viterbi(score, max_jump, 0.35)
        return col, feat[rows, col]

    def tidy(z):
        ok = _hysteresis(z, p.boundary_z, p.boundary_z_low)
        # the averaging along the membrane smears a boundary into the start of a gap; its true end is
        # where the response has fallen to half of what it is along the run
        for a, b in runs(ok):
            half = 0.5 * float(np.median(z[a:b]))
            while a < b and z[a] < half:
                ok[a] = False
                a += 1
            while b > a and z[b - 1] < half:
                ok[b - 1] = False
                b -= 1
        return _tidy_resolved(ok & rb.valid, ds, p.min_boundary_run_nm, p.min_gap_nm)

    # Where to look depends only on the centre line, never on how wide the band was drawn: each side is
    # searched outward from the centre line, and of several edges the one nearer the centre is preferred.
    res = {}
    if mode == DARK_BAND:
        # compare the band centre with ground clearly outside the band, not with its own flanks
        band_z, _, sig = detectors(p.dark_band_scale_nm)
        rb.noise = sig
        rb.line_z = band_z.astype(np.float32)
        col_c, z_c = follow(band_z, np.exp(-0.5 * (tt / 60.0) ** 2) + 0 * hw[:, None], np.abs(tt) <= 80.0 + 0 * hw[:, None])
        centre = ndi.gaussian_filter1d(t[col_c], max(30.0 / ds, 1.0), mode="nearest")
        ok_c = tidy(z_c)
        rb.extra["ridge_nm"] = centre
        # the flanks of this band are soft, so its width is read at half depth: from the darkest point
        # outwards to where the profile has risen half-way to the brightest ground within reach
        core = np.abs(tt - centre[:, None]) <= 20.0
        vmin = np.where(core, sm, np.inf).min(1)
        nmed = max(3, int(round(50.0 / ds)) | 1)
        for side, name in ((-1, "left"), (+1, "right")):
            rel = side * (tt - centre[:, None])
            region = (rel > 0) & (rel <= 150.0)
            shoulder = np.where(region, sm, -np.inf).max(1)
            half = 0.5 * (vmin + shoulder)
            cross = region & (sm >= half[:, None])
            first = np.argmax(cross, 1) if side > 0 else T - 1 - np.argmax(cross[:, ::-1], 1)
            found = cross.any(1)
            z_e = (shoulder - vmin) / sig
            ok_e = tidy(np.where(found, z_e, 0.0)) & ok_c
            outer = side * t[first].astype(np.float64)
            outer = _interp_over(outer, ok_e) if ok_e.any() else outer
            outer = ndi.median_filter(outer, size=nmed, mode="nearest")
            rb.extra[f"dp_{name}"] = outer.astype(np.float32)
            res[name] = dict(outer=outer, ok=ok_e, kind=np.where(ok_e, EDGE, NONE), z=z_e)
    else:
        line_z, step_z, sig = detectors(p.feature_scale_nm)
        k_line = max(1, int(round(p.feature_scale_nm / dt)))
        rb.noise = sig
        rb.line_z = line_z.astype(np.float32)
        for side, name in ((-1, "left"), (+1, "right")):
            d_out = side * tt + 0 * hw[:, None]                 # outward distance from the centre line
            allowed = (d_out >= p.inner_guard_nm) & (d_out <= p.search_nm)
            prior = np.exp(-np.maximum(d_out, 0.0) / p.search_decay_nm)
            col_m, z_m = follow(line_z, prior, allowed)         # cell membrane
            col_e, z_e = follow(side * step_z, prior, allowed)  # step to brighter ground
            ok_m, ok_e = tidy(z_m), tidy(z_e)
            # a step to brighter ground also answers the line detector, just inside the step: a line needs
            # brighter ground on both of its sides
            inner = sm[rows, np.clip(col_m - side * k_line, 0, T - 1)]
            outer_g = sm[rows, np.clip(col_m + side * k_line, 0, T - 1)]
            here = sm[rows, col_m]
            one_sided = (np.minimum(inner, outer_g) - here) < 0.3 * (0.5 * (inner + outer_g) - here)
            ok_m &= ~(one_sided & (outer_g > inner))
            rb.extra[f"dp_{name}"] = (side * t[col_m]).astype(np.float32)
            tm, te = side * t[col_m], side * t[col_e]           # outward distances from the centre line
            # a membrane far beyond a clear band edge belongs to something else; and the bright side of a
            # membrane is not a band edge
            ok_m &= ~(ok_e & (tm - te > p.rara_max_nm))
            ok_e &= ~ok_m
            outer = np.where(ok_m, tm, te)
            ok_o = ok_m | ok_e
            outer = _interp_over(outer, ok_o) if ok_o.any() else outer
            res[name] = dict(outer=outer, ok=ok_o, kind=np.where(ok_m, LINE, np.where(ok_e, EDGE, NONE)),
                             z=np.where(ok_m, z_m, z_e))

    L, R = res["left"], res["right"]
    thick = R["outer"] + L["outer"]
    both = L["ok"] & R["ok"] & (thick >= p.min_thickness_nm) & (thick <= p.max_thickness_nm) & rb.valid
    both = _tidy_resolved(both, ds, 25.0, 0.0)
    left, right = -L["outer"], R["outer"]
    rb.left_nm = np.where(L["ok"], left, np.nan)
    rb.right_nm = np.where(R["ok"], right, np.nan)
    rb.left_kind = L["kind"].astype(np.int8)
    rb.right_kind = R["kind"].astype(np.int8)
    rb.left_z, rb.right_z = L["z"], R["z"]
    rb.resolved = both
    rb.thickness_nm = np.where(both, thick, np.nan)

    inner = (tt > (left + 0.25 * thick)[:, None]) & (tt < (right - 0.25 * thick)[:, None])
    cnt = inner.sum(1)
    interior = np.where(inner, sm, 0.0).sum(1) / np.maximum(cnt, 1)
    rb.interior = np.where(both & (cnt > 0), interior, np.nan)

    rb.rara_left_nm = np.full(S, np.nan)
    rb.rara_right_nm = np.full(S, np.nan)
    rb.densa_nm = np.full(S, np.nan)
    if p.split_layers and rb.px_nm <= p.rara_max_px_nm and mode == BETWEEN_LINES:
        _split_layers(rb, p)
    return rb


def _split_layers(rb: Ribbon, p: Params) -> None:
    """Lamina rara (lucent, next to each membrane) and lamina densa (the darker core), where visible.

    Only attempted where both boundaries are membranes. The profile between them is averaged over a longer
    stretch of membrane; the layers count as resolved when it shows a bright shoulder on each side with a
    darker core between, the core being darker than the lower shoulder by a set fraction of the
    shoulder-to-membrane contrast. The densa then runs between the two half-way points from shoulder to
    core. Where the band is a single even grey (the usual case at lower magnification) nothing is reported.
    """
    t, dt, ds = rb.t_nm, rb.dt_nm, max(rb.ds_nm, 1e-6)
    sm = ndi.gaussian_filter1d(rb.smooth, p.rara_smooth_along_nm / ds, axis=0, mode="nearest")
    two_lines = rb.resolved & (rb.left_kind == LINE) & (rb.right_kind == LINE)
    ok = np.zeros(len(two_lines), bool)
    rl = np.full(len(ok), np.nan)
    rr = np.full(len(ok), np.nan)
    for i in np.nonzero(two_lines)[0]:
        a = int(round((rb.left_nm[i] - t[0]) / dt))
        b = int(round((rb.right_nm[i] - t[0]) / dt))
        if b - a < 8:
            continue
        prof = sm[i, a:b + 1]
        n = len(prof)
        jl = int(np.argmax(prof[: n // 2]))
        jr = n - 1 - int(np.argmax(prof[::-1][: n // 2]))
        if jr - jl < 3 or jl == 0 or jr == n - 1:
            continue
        jc = jl + int(np.argmin(prof[jl:jr + 1]))
        core = float(prof[jc])
        low_shoulder = float(min(prof[jl], prof[jr]))
        contrast = low_shoulder - float(max(prof[0], prof[-1]))        # shoulder above membrane
        if contrast <= 0 or low_shoulder - core < max(p.rara_contrast * contrast, 2.0):
            continue
        left_half = np.nonzero(prof[jl:jc + 1] <= 0.5 * (prof[jl] + core))[0]
        right_half = np.nonzero(prof[jc:jr + 1][::-1] <= 0.5 * (prof[jr] + core))[0]
        if len(left_half) == 0 or len(right_half) == 0:
            continue
        rl[i] = (jl + left_half[0]) * dt
        rr[i] = (n - 1 - (jr - right_half[0])) * dt
        densa = (n - 1) * dt - rl[i] - rr[i]
        ok[i] = max(rl[i], rr[i]) <= p.rara_max_nm and densa >= p.densa_min_nm
    ok = _tidy_resolved(ok, ds, p.rara_run_nm, 0.0)
    rb.rara_left_nm = np.where(ok, rl, np.nan)
    rb.rara_right_nm = np.where(ok, rr, np.nan)
    rb.densa_nm = np.where(ok, rb.thickness_nm - rl - rr, np.nan)


def pixel_noise(raw: np.ndarray) -> float:
    """Grey-level noise of single samples, from the difference between neighbours along the membrane."""
    d = np.diff(raw, axis=0)
    return _mad_sigma(d) / np.sqrt(2.0)


def make_ribbon(image_f32: np.ndarray, path: Path, px_nm: float, p: Params,
                half_nm: float | None = None, measure: bool = True, mode: str = BETWEEN_LINES) -> Ribbon:
    half = half_nm or ribbon_half_width(path, p)
    t_nm, raw = sample_ribbon(image_f32, path, px_nm, half)
    dt = float(t_nm[1] - t_nm[0])
    # a profile is usable when its central part (the band and a margin) lies inside the image
    need = np.abs(t_nm) <= min(half, 200.0)
    valid = ~np.isnan(raw[:, need]).any(1)
    filled = _fill_nan(raw)
    # noisier pictures are averaged over a longer stretch of membrane (SBF-SEM needs about 2.5x)
    boost = float(np.clip(pixel_noise(filled) / p.noise_reference, 1.0, 3.0))
    sig_s = boost * p.smooth_along_nm / max(path.step_nm, 1e-6)
    sig_t = boost * p.smooth_across_nm / dt
    smooth = ndi.gaussian_filter(filled, (sig_s, sig_t), mode="nearest")
    rb = Ribbon(path, px_nm, t_nm, raw, smooth, valid)
    rb.extra["smoothing_boost"] = boost
    if measure:
        find_boundaries(rb, p, mode=mode)
    return rb


def band_polarity(image_f32: np.ndarray, paths: list[Path], px_nm: float, threshold: float = 7.0) -> tuple[str, float]:
    """Does the annotated band have something darker running along its border (a grey band between
    membranes), or is the band itself the darkest thing there (a single dark band)?

    Returns (mode, grey of the band centre minus the darkest point of its border, taking the clearer side).
    """
    vals = []
    for path in paths:
        hw = float(np.median(path.half_width_nm))
        t_nm, raw = sample_ribbon(image_f32, path, px_nm, hw + 60.0)
        prof = np.nanmean(raw, axis=0)
        if not np.isfinite(prof).all():
            continue
        prof = ndi.gaussian_filter1d(prof, max(4.0 / (t_nm[1] - t_nm[0]), 0.5))
        centre = prof[np.abs(t_nm) <= 0.35 * hw]
        best = -np.inf
        for side in (-1.0, 1.0):                       # a dark border on either side is enough
            ring = prof[(side * t_nm >= 0.6 * hw) & (side * t_nm <= hw + 40.0)]
            if centre.size and ring.size:
                best = max(best, centre.mean() - ring.min())
        if np.isfinite(best):
            vals.append((best, path.length_nm))
    if not vals:
        return BETWEEN_LINES, 0.0
    v = np.array(vals)
    value = float(np.average(v[:, 0], weights=np.maximum(v[:, 1], 1.0)))
    return (BETWEEN_LINES if value >= threshold else DARK_BAND), value
