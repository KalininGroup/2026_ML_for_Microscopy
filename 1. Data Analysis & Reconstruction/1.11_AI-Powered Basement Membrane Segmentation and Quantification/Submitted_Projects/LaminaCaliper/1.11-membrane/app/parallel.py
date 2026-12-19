"""core.measure_lines with one traced line per processor core. Faster, same numbers.

core.py measures each traced line on its own (positions, side orientation), so lines can be measured
side by side and put together again exactly as core.measure_lines does it. Nothing is computed
differently; only the pooled median, quartiles and mean profile are taken after joining, from the
same values.
"""
import os

import numpy as np
from joblib import Parallel, delayed

import core
from profile_check import END_MARGIN_PX

JOBS = max(1, min(6, (os.cpu_count() or 2) - 2))


def _one(img, px_nm, polyline, half_width_nm, step_nm):
    """core.measure_lines on one line; None if that line has no measurable position."""
    try:
        return core.measure_lines(img, px_nm, [polyline], half_width_nm, step_nm)
    except ValueError as e:
        if "no measurable position" in str(e):
            return None
        raise


def measure_lines(img, px_nm, polylines, half_width_nm=200, step_nm=25):
    """The result of core.measure_lines(img, px_nm, polylines, ...), computed in parallel.

    For line k: pos_i = (offset_k + target_i) / 1000, offset_k = sum of the arc lengths of the
    lines before it; all per-position arrays are the lines' own arrays put end to end.
    """
    img = np.asarray(img, float)
    if JOBS == 1 or len(polylines) < 2:
        return core.measure_lines(img, px_nm, polylines, half_width_nm, step_nm)
    parts = Parallel(n_jobs=JOBS)(delayed(_one)(img, px_nm, p, half_width_nm, step_nm)
                                  for p in polylines)
    h, w = img.shape
    kept, pos, line, offset, n_border = [], [], [], 0.0, 0
    for k, (polyline, part) in enumerate(zip(polylines, parts)):
        path, s_px = core.pixel_path(polyline, 1.0)          # as in core.measure_lines
        if len(path) < 2:
            continue
        s_nm = s_px * px_nm
        targets = np.arange(step_nm / 2, s_nm[-1], step_nm)
        idx = np.clip(np.searchsorted(s_nm, targets), 0, len(path) - 1)
        r, c = path[idx].T
        m = END_MARGIN_PX
        inside = (r >= m) & (r < h - m) & (c >= m) & (c < w - m)
        n_border += int((~inside).sum())
        if part is not None:
            kept.append(part)
            pos += list((offset + targets[inside]) / 1000)
            line += [k] * int(inside.sum())
        offset += s_nm[-1]
    if not kept:
        raise ValueError("no measurable position: line too short or too close to the border")

    join = lambda key: np.concatenate([p[key] for p in kept])
    out = {key: join(key) for key in ("sep_nm", "used", "rejected", "xy", "t_left_nm",
                                       "t_right_nm", "mid_xy", "normal_xy", "axis_xy")}
    used = out["used"]
    strip = np.hstack([p["strip"] for p in kept])
    good = out["sep_nm"][used]
    q25, q50, q75 = np.percentile(good, [25, 50, 75]) if len(good) else (np.nan,) * 3
    x_nm = kept[0]["x_nm"]
    out.update(
        strip=strip, x_nm=x_nm, pos_um=np.array(pos), line=np.array(line),
        n_used=int(used.sum()), n_rejected=int((~used).sum()), n_skipped_border=n_border,
        reason=[reason for p in kept for reason in p["reason"]],
        n_side_flipped=sum(p["n_side_flipped"] for p in kept),
        fit={key: np.concatenate([p["fit"][key] for p in kept]) for key in kept[0]["fit"]},
        median_sep_nm=float(q50), iqr_nm=float(q75 - q25),
        sep_corrected_nm=core.oblique_correction(out["sep_nm"]),
        mean_profile=dict(
            x_nm=x_nm,
            intensity=strip[:, used].mean(axis=1) if used.any() else np.full(len(x_nm), np.nan),
            minima_nm=(float(np.median(out["t_left_nm"][used])),
                       float(np.median(out["t_right_nm"][used])))
            if used.any() else (np.nan, np.nan)),
        px_nm=float(px_nm), step_nm=float(step_nm), half_width_nm=float(half_width_nm),
        convention_text=core.CONVENTION, version=core.VERSION)
    return out
