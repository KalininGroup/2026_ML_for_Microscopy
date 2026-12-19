"""Serial sections (SBF-SEM): follow each membrane from slice to slice and measure it in 3-D.

Starting from one slice with a mask, every traced path is carried to the neighbouring slice by matching the
grey-value profile across the membrane, point by point, and so on through the stack. Point k of a path is
the same piece of membrane in every slice, which gives three things a single section cannot:

* the tilt of the membrane against the cutting direction, and with it a thickness corrected for oblique
  sectioning (apparent thickness x cos(tilt));
* whether a stretch with no visible band is still missing in the next slices (a hole) or only in one (noise);
* membrane area instead of length.

Slices are assumed to be registered to each other, as block-face images are. No alignment is done here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .analysis import Flag, ImageResult, analyse
from .config import Params
from .ribbon import _fill_nan, _viterbi, band_polarity, runs, sample_ribbon
from .trace import Path, TraceResult, trace_mask


CLEAR_PCT = 60.0      # a membrane must be seen on at least this share of its length for a persistent
                      # unclear stretch on it to be called a gap


@dataclass
class VolumeResult:
    slices: list[ImageResult]          # one per slice, in stack order
    order: list[int]                   # stack indices in the order they were processed from the seed
    seed: int
    z_spacing_nm: float
    px_nm: float
    sites: pd.DataFrame                # all slices; adds slice, tilt_deg, thickness_corrected_nm
    flags: list[Flag]
    summary: dict
    shift_nm: dict                     # (slice, path_id) -> lateral movement from the previous slice


def trace_from_paths(paths: list[Path], shape, px_nm: float) -> TraceResult:
    """A TraceResult for ready-made paths (no skeleton involved): a band is drawn around every path."""
    H, W = shape
    seed = -np.ones(shape, np.int32)
    for pth in paths:
        yy = np.round(pth.yx[:, 0]).astype(int)
        xx = np.round(pth.yx[:, 1]).astype(int)
        ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        seed[yy[ok], xx[ok]] = pth.id
    if not paths or (seed < 0).all():
        return TraceResult(paths, [], seed >= 0, seed >= 0, None)
    radius = float(np.median(np.concatenate([p.half_width_nm for p in paths]))) / px_nm
    dist, (iy, ix) = ndi.distance_transform_edt(seed < 0, return_indices=True)
    mask = dist <= max(radius, 1.0)
    label = np.where(mask, seed[iy, ix], -1).astype(np.int32)
    return TraceResult(paths, [], seed >= 0, mask, label)


def follow_path(img_prev: np.ndarray, img_next: np.ndarray, path: Path, px_nm: float, p: Params):
    """Move ``path`` (drawn on ``img_prev``) onto the same membrane in ``img_next``.

    Returns (new path, lateral shift in nm per point, match quality 0..1 per point).
    """
    hw = float(np.median(path.half_width_nm))
    win_nm = hw + 60.0
    half = win_nm + p.max_slice_shift_nm + 10.0
    t_nm, a = sample_ribbon(img_prev, path, px_nm, half)
    _, b = sample_ribbon(img_next, path, px_nm, half)
    dt, ds = float(t_nm[1] - t_nm[0]), max(path.step_nm, 1e-6)
    inside = ~(np.isnan(a).any(1) | np.isnan(b).any(1))
    sig = (60.0 / ds, 6.0 / dt)
    a = ndi.gaussian_filter(_fill_nan(a), sig, mode="nearest")
    b = ndi.gaussian_filter(_fill_nan(b), sig, mode="nearest")
    J = int(round(p.max_slice_shift_nm / dt))
    w = int(round(win_nm / dt))
    c = len(t_nm) // 2
    ref = a[:, c - w:c + w + 1]
    ref = ref - ref.mean(1, keepdims=True)
    rn = np.sqrt((ref ** 2).sum(1)) + 1e-6
    score = np.zeros((len(a), 2 * J + 1), np.float32)
    for j in range(-J, J + 1):
        cand = b[:, c - w + j:c + w + 1 + j]
        cand = cand - cand.mean(1, keepdims=True)
        score[:, j + J] = (ref * cand).sum(1) / (rn * (np.sqrt((cand ** 2).sum(1)) + 1e-6))
    score[~inside] = 0.0
    col = _viterbi(score * 6.0, max(1, int(np.ceil(0.6 * ds / dt))), 0.25)
    quality = score[np.arange(len(a)), col]
    shift = (col - J) * dt
    shift = np.where(quality > 0.15, shift, 0.0)
    shift = ndi.gaussian_filter1d(shift.astype(np.float64), 40.0 / ds, mode="nearest")
    yx = path.yx + path.normal * (shift / px_nm)[:, None]
    d = np.gradient(yx, axis=0)
    norm = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    tang = d / norm[:, None]
    normal = np.stack([-tang[:, 1], tang[:, 0]], 1)
    s_nm = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(yx, axis=0).T))]) * px_nm
    return Path(path.id, yx, s_nm, normal, path.half_width_nm.copy(), path.closed, path.nodes, dict(path.meta)), \
        shift, np.clip(quality, 0.0, 1.0)


def analyse_stack(images: list[np.ndarray], px_nm: float, seed_index: int, seed_mask: np.ndarray,
                  p: Params | None = None, names: list[str] | None = None, progress=None,
                  organ: str = "", sample: str = "") -> VolumeResult:
    p = p or Params()
    say = progress or (lambda *_: None)
    n = len(images)
    names = names or [f"slice {i}" for i in range(n)]
    imgs = [np.asarray(im, np.float32) for im in images]
    seed_trace = trace_mask(seed_mask, px_nm, p)
    if p.appearance in ("between_lines", "dark_band"):
        mode = p.appearance
    else:
        mode, _ = band_polarity(imgs[seed_index], seed_trace.paths, px_nm)
    p_fixed = replace(p, appearance=mode)

    traces: dict[int, TraceResult] = {seed_index: seed_trace}
    shifts: dict = {}
    quality: dict = {}
    order = [seed_index]
    for direction in (-1, 1):
        cur = seed_index
        paths = seed_trace.paths
        while 0 <= cur + direction < n:
            nxt = cur + direction
            say(f"following membranes into {names[nxt]}", 0.05 + 0.35 * len(order) / n)
            moved = []
            for pth in paths:
                q, sh, ql = follow_path(imgs[cur], imgs[nxt], pth, px_nm, p)
                moved.append(q)
                shifts[(nxt, pth.id)] = sh * direction      # movement per +1 slice
                quality[(nxt, pth.id)] = ql
            traces[nxt] = trace_from_paths(moved, imgs[nxt].shape, px_nm)
            order.append(nxt)
            paths, cur = moved, nxt

    results: list[ImageResult] = [None] * n
    reference = None
    for k, i in enumerate(order):
        say(f"measuring {names[i]}", 0.4 + 0.5 * k / n)
        results[i] = analyse(imgs[i], None, px_nm, p_fixed, name=names[i], trace=traces[i],
                             reference_thickness_nm=reference, organ=organ, sample=sample,
                             source="seed mask" if i == seed_index else "followed from the seed slice",
                             slice_index=i)
        if reference is None and np.isfinite(results[i].summary["thickness_median_nm"]):
            reference = results[i].summary["thickness_median_nm"]

    # ---- 3-D quantities ---------------------------------------------------------------------
    dz = float(p.z_spacing_nm)
    frames = []
    for i in range(n):
        df = results[i].sites.copy()
        df.insert(0, "slice", i)
        df["point"] = df.groupby("path_id").cumcount()
        tilt = np.full(len(df), np.nan)
        qual = np.full(len(df), np.nan)
        for pid, idx in df.groupby("path_id").indices.items():
            # signed mean of the movement into and out of this slice: tracking noise partly cancels,
            # a real tilt does not
            moves = [shifts[key] for key in ((i, pid), (i + 1, pid)) if key in shifts]
            if moves:
                m = np.abs(np.mean([mv[:len(idx)] for mv in moves], axis=0))
                tilt[idx[:len(m)]] = np.degrees(np.arctan2(m, dz))
            if (i, pid) in quality:
                qual[idx] = quality[(i, pid)][:len(idx)]
        df["tilt_deg"] = tilt
        df["thickness_corrected_nm"] = df["thickness_nm"] * np.cos(np.radians(df["tilt_deg"].fillna(0.0)))
        df["match_quality"] = qual
        frames.append(df)
    sites = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # ---- gaps that persist through the stack --------------------------------------------------
    flags: list[Flag] = []
    for i in range(n):
        for f in results[i].flags:
            flags.append(f)
    gap_runs = []
    path_ids = sorted({pth.id for pth in seed_trace.paths})
    for pid in path_ids:
        lost = []
        for i in range(n):
            rb = results[i].ribbon(pid)
            lost.append(None if rb is None else ((rb.left_kind == 0) & (rb.right_kind == 0) & rb.valid))
        m = min(len(x) for x in lost if x is not None)
        grid = np.array([x[:m] if x is not None else np.zeros(m, bool) for x in lost])     # slices x points
        ds = max(seed_trace.paths[path_ids.index(pid)].step_nm, 1e-6)
        grid = ndi.binary_closing(grid, structure=np.ones((1, max(1, int(40.0 / ds))), bool))
        lab, k = ndi.label(grid, structure=np.ones((3, 3)))
        for sl in ndi.find_objects(lab):
            depth = sl[0].stop - sl[0].start
            length = (sl[1].stop - sl[1].start) * ds
            if length < p.min_gap_nm:
                continue
            gap_runs.append({"path_id": pid, "first_slice": sl[0].start, "n_slices": depth, "length_nm": length,
                             "a": sl[1].start, "b": sl[1].stop, "membrane_clear_pct": float(100.0 * (1.0 - grid.mean()))})
    for g in gap_runs:
        for i in range(g["first_slice"], g["first_slice"] + g["n_slices"]):
            for f in results[i].flags:
                if f.path_id == g["path_id"] and f.kind in ("gap", "uncertain_gap") and f.s1_nm > f.s0_nm:
                    rb = results[i].ribbon(f.path_id)
                    a = int(np.searchsorted(rb.path.s_nm, f.s0_nm))
                    if g["a"] - 3 <= a <= g["b"] + 3:
                        f.note = f"seen in {g['n_slices']} consecutive slice(s); " + f.note
                        # persistence only argues for a hole where the membrane is otherwise clearly seen;
                        # on a membrane that is unclear nearly everywhere it only says the picture is unclear
                        if g["n_slices"] >= 2 and f.kind == "uncertain_gap" and g["membrane_clear_pct"] >= CLEAR_PCT:
                            f.kind, f.confidence = "gap", "medium"
    for r in results:                                     # counts changed: refresh the per-slice summaries
        for kind in ("gap", "uncertain_gap"):
            r.summary[f"n_{kind}"] = sum(1 for f in r.flags if f.kind == kind)
        r.summary["n_gaps"], r.summary["n_possible_gaps"] = r.summary["n_gap"], r.summary["n_uncertain_gap"]

    s: dict = {"n_slices": n, "seed_slice": seed_index, "z_spacing_nm": dz, "pixel_size_nm": float(px_nm),
               "appearance": mode, "n_membranes": len(path_ids)}
    th = sites["thickness_nm"].to_numpy(float) if len(sites) else np.zeros(0)
    tc = sites["thickness_corrected_nm"].to_numpy(float) if len(sites) else np.zeros(0)
    ok = np.isfinite(th)
    s["thickness_apparent_median_nm"] = float(np.median(th[ok])) if ok.any() else float("nan")
    s["thickness_corrected_median_nm"] = float(np.median(tc[ok])) if ok.any() else float("nan")
    s["measured_fraction_pct"] = float(100.0 * ok.mean()) if len(th) else 0.0
    tl = sites["tilt_deg"].to_numpy(float) if len(sites) else np.zeros(0)
    s["tilt_median_deg"] = float(np.nanmedian(tl)) if np.isfinite(tl).any() else float("nan")
    area = 0.0
    for i in range(n):
        for pth in traces[i].paths:
            mv = shifts.get((i + 1, pth.id))
            seg = np.gradient(pth.s_nm)
            area += float(np.sum(seg * (np.sqrt(dz ** 2 + mv[:len(seg)] ** 2) if mv is not None else dz)))
    s["membrane_area_um2"] = area / 1e6
    s["n_gaps_single_slice"] = int(sum(1 for g in gap_runs if g["n_slices"] == 1))
    s["n_gaps_persistent"] = int(sum(1 for g in gap_runs if g["n_slices"] >= 2))
    s["n_gaps_confirmed"] = int(sum(1 for g in gap_runs if g["n_slices"] >= 2 and g["membrane_clear_pct"] >= CLEAR_PCT))
    q = sites["match_quality"].to_numpy(float) if len(sites) else np.zeros(0)
    s["match_quality_median"] = float(np.nanmedian(q)) if np.isfinite(q).any() else float("nan")
    s["gap_runs"] = gap_runs
    say("done", 1.0)
    return VolumeResult(results, order, seed_index, dz, px_nm, sites, flags, s, shifts)
