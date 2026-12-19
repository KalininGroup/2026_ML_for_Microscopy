"""Headless measurement core of LaminaCaliper.

Image + pixel size + hand-drawn polyline -> SEPARATION per position.

This module contains NO measurement rule of its own. It turns a polyline into
the pixel path that the existing pipeline expects and then calls
  profile_check.run_profiles  (normal direction, profile sampling)
  separation.point_noise      (noise level around the point)
  separation.measure(..., rule="b")   (the two dark lines)
Everything is done at the image's native pixel size; nothing is resampled.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))   # analysis modules live in src/
sys.path.insert(0, str(_ROOT))
import separation as sep                                    # noqa: E402
from profile_check import END_MARGIN_PX, HALF_LEN_NM, run_profiles  # noqa: E402

VERSION = "core-0.5"   # 0.2-0.5 change display outputs only; measured values are those of 0.1
RULE = "b"
CONVENTION = (
    "SEPARATION is the distance between the centres of the two dark lines flanking the "
    "basement membrane, each found by separation.py rule (b) and fitted with a Gaussian "
    "along the normal to the traced line at the native pixel size; it is not corrected "
    "for oblique sectioning and is not proven to equal basement-membrane thickness.")


def oblique_correction(sep_nm):
    """SEPARATION * pi/4: the oblique-sectioning correction of Viana 2022.

    The factor assumes that membrane orientation relative to the section plane is
    isotropic. That is NOT justified for traced membranes, which are selected by the
    person who draws them. It is offered, not applied: sep_nm stays uncorrected.
    """
    return np.asarray(sep_nm, float) * np.pi / 4


def arc_length(xy):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]


def pixel_path(polyline_xy, step_px):
    """Polyline (x = column, y = row, native pixels) -> integer (row, col) path with
    about one point per pixel, plus the arc length (px) of every point."""
    xy = np.asarray(polyline_xy, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2:
        raise ValueError("polyline_xy must be an (N >= 2, 2) array of x, y")
    s = arc_length(xy)
    fine = np.r_[np.arange(0, s[-1], step_px), s[-1]]
    pts = np.c_[np.interp(fine, s, xy[:, 1]), np.interp(fine, s, xy[:, 0])]
    pts = np.rint(pts).astype(int)
    keep = np.r_[True, np.any(np.diff(pts, axis=0) != 0, axis=1)]
    return pts[keep], fine[keep]


def measure_points(img, px_nm, path, idx):
    """Apply the existing pipeline at path[idx]. path is an integer (row, col) array.

    Returns one dict per point: the output of separation.measure plus 'raw', the
    oriented profile as a function of the offset in nm (higher-background side left).
    """
    picks = [(0, int(j)) for j in idx]
    rows, profs, t_nm = run_profiles(img, None, px_nm, [path], picks, np.zeros(img.shape))
    out = []
    for ro, prof in zip(rows, profs):
        sgn = -1.0 if ro["bg_right"] > ro["bg_left"] else 1.0
        raw = lambda x, prof=prof, sgn=sgn: np.interp(sgn * np.asarray(x), t_nm, prof)
        sigma = sep.point_noise(img, ro["row"], ro["col"], px_nm)
        m = sep.measure(raw, px_nm, sigma, rule=RULE)
        # image (x, y) halfway between the two fitted lines (independent of the flip)
        mid_px = sgn * (m["t_left"] + m["t_right"]) / 2 / px_nm
        # bright level used as the baseline of both fits (same smoothing as the rule),
        # kept only so that the fitted curves can be drawn
        base = np.nan
        if np.isfinite(m["bright_pos"]):
            smooth = ndi.gaussian_filter1d(raw(sep.GRID), px_nm)
            base = float(smooth[np.argmin(np.abs(sep.GRID - m["bright_pos"]))])
        m.update(raw=raw, row=ro["row"], col=ro["col"], baseline=base,
                 axis_x=sgn * ro["normal_c"], axis_y=sgn * ro["normal_r"],
                 mid_x=ro["col"] + mid_px * ro["normal_c"],
                 mid_y=ro["row"] + mid_px * ro["normal_r"],
                 normal_x=ro["normal_c"], normal_y=ro["normal_r"])
        out.append(m)
    _one_side_per_piece(out, path, idx)
    return out


def _one_side_per_piece(points, path, idx):
    """Display orientation only. The rule runs with the brighter background on the left, decided
    position by position; where both sides are about equally bright that flips between
    neighbours. Here the side is decided once for the whole piece (majority vote) and the other
    positions are mirrored AFTER measuring, so sep, used and mid_x/mid_y do not change."""
    side = []
    for j, m in zip(idx, points):
        tr, tc = path[min(j + 15, len(path) - 1)] - path[max(j - 15, 0)]     # tangent along piece
        # which side of the drawn line this profile's "left" is (the normal's own sign is arbitrary)
        side.append(1 if tc * m["axis_y"] - tr * m["axis_x"] >= 0 else -1)
    majority = 1 if sum(side) >= 0 else -1
    swap = str.maketrans({"<": ">", ">": "<"})
    for s, m in zip(side, points):
        m["flipped"] = s != majority
        if not m["flipped"]:
            continue
        raw = m["raw"]
        m["raw"] = lambda x, raw=raw: raw(-np.asarray(x))
        m["t_left"], m["t_right"] = -m["t_right"], -m["t_left"]
        for k in ("err", "depth", "fwhm"):
            m[f"{k}_left"], m[f"{k}_right"] = m[f"{k}_right"], m[f"{k}_left"]
        m["bright_pos"] = -m["bright_pos"]
        m["axis_x"], m["axis_y"] = -m["axis_x"], -m["axis_y"]
        m["reason"] = (m["reason"].replace("left", "<").replace("right", ">").translate(swap)
                       .replace("<", "left").replace(">", "right"))


def measure_lines(img, px_nm, polylines, half_width_nm=200, step_nm=25):
    """measure() for several separate polylines of one image, pooled.
    pos_um runs on from one polyline to the next; 'line' says which one."""
    img = np.asarray(img, float)
    if not 0 < half_width_nm <= HALF_LEN_NM:
        raise ValueError(f"half_width_nm must be in (0, {HALF_LEN_NM}]")
    H, W = img.shape
    half = int(half_width_nm // px_nm)
    x_nm = np.arange(-half, half + 1) * px_nm          # one sample per native pixel
    pts, pos, line, offset, n_border = [], [], [], 0.0, 0
    for li, poly in enumerate(polylines):
        path, s_px = pixel_path(poly, 1.0)
        if len(path) < 2:
            continue
        s_nm = s_px * px_nm
        targets = np.arange(step_nm / 2, s_nm[-1], step_nm)
        idx = np.clip(np.searchsorted(s_nm, targets), 0, len(path) - 1)
        r, c = path[idx].T
        m = END_MARGIN_PX
        inside = (r >= m) & (r < H - m) & (c >= m) & (c < W - m)
        n_border += int((~inside).sum())
        if inside.any():
            pts += measure_points(img, px_nm, path, idx[inside])
            pos += list((offset + targets[inside]) / 1000)
            line += [li] * int(inside.sum())
        offset += s_nm[-1]
    if not pts:
        raise ValueError("no measurable position: line too short or too close to the border")

    used = np.array([p["reason"] == "" for p in pts])
    strip = np.column_stack([p["raw"](x_nm) for p in pts])   # (offset, position)
    pick = lambda key: np.where(used, np.array([p[key] for p in pts], float), np.nan)
    sep_nm, t_left, t_right = pick("sep"), pick("t_left"), pick("t_right")
    good = sep_nm[used]
    q25, q50, q75 = np.percentile(good, [25, 50, 75]) if len(good) else (np.nan,) * 3
    return dict(
        strip=strip, x_nm=x_nm, sep_nm=sep_nm, pos_um=np.array(pos), line=np.array(line),
        used=used, rejected=~used, n_used=int(used.sum()), n_rejected=int((~used).sum()),
        n_skipped_border=n_border, reason=[p["reason"] for p in pts],
        n_side_flipped=int(sum(p["flipped"] for p in pts)),   # display orientation only
        xy=np.array([[p["col"], p["row"]] for p in pts]),
        t_left_nm=t_left, t_right_nm=t_right,
        mid_xy=np.c_[pick("mid_x"), pick("mid_y")],
        normal_xy=np.array([[p["normal_x"], p["normal_y"]] for p in pts]),
        axis_xy=np.array([[p["axis_x"], p["axis_y"]] for p in pts]),   # direction of +offset
        fit={k: pick(k) for k in ("baseline", "depth_left", "depth_right",
                                  "fwhm_left", "fwhm_right")},
        median_sep_nm=float(q50), iqr_nm=float(q75 - q25),
        sep_corrected_nm=oblique_correction(sep_nm),      # offered, not applied
        mean_profile=dict(
            x_nm=x_nm,
            intensity=strip[:, used].mean(axis=1) if used.any() else np.full(len(x_nm), np.nan),
            # medians of the per-profile rule results; no second search on the mean
            minima_nm=(float(np.median(t_left[used])), float(np.median(t_right[used])))
            if used.any() else (np.nan, np.nan)),
        px_nm=float(px_nm), step_nm=float(step_nm), half_width_nm=float(half_width_nm),
        convention_text=CONVENTION, version=VERSION)


def measure(img, px_nm, polyline_xy, half_width_nm=200, step_nm=25):
    """SEPARATION along one hand-drawn polyline.

    img          2-D grey image at its native resolution
    px_nm        native pixel size, nm
    polyline_xy  (N, 2) vertices, x = column, y = row, native pixels
    Positions closer than step_nm are not sampled; neighbouring positions are not
    independent samples, so only median and IQR are returned (no standard error).
    A profile without two clear dark minima is flagged (rejected) and excluded.
    """
    return measure_lines(img, px_nm, [polyline_xy], half_width_nm, step_nm)
