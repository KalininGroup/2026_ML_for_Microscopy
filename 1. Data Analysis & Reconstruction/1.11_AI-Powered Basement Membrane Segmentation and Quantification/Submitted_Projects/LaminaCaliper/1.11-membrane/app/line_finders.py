"""The ridge filter (P3g, no training) and the hybrid line, for the comparison screen.
Display only: nothing here changes a measured value. Nothing is fitted.

The filter is p3g_method.py applied with the stored parameters of one fold; the hybrid is the
construction of hybrid_v1.py (midpoint of the nearest filter line on each side of the detector
line), copied here because importing that script changes the thread settings of the process.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import filters as skfilters

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))   # analysis modules live in src/
sys.path.insert(0, str(_ROOT))
import core                                                     # noqa: E402
import p3g_method as p3g                                        # noqa: E402
from profile_check import OUT                                   # noqa: E402

WINDOW_NM, INNER_NM, HALF_STRIP_NM = 100.0, 10.0, 3.9          # hybrid_v1.py
STEP_NM, HAND_NM, MIN_PIECE_PX = 25.0, 200.0, 40                # as for the other lines


def filter_parameters(fold):
    """Parameters fitted on the four training images other than TEM <fold>."""
    d = pd.read_csv(OUT / "p3g" / "p3g_folds.csv")
    row = d[d.held_out == f"TEM {fold}"]
    assert len(row) == 1, fold
    r = row.iloc[0]
    return (r.p1_filter, float(r.p2_sigma_nm), float(r.p3_percentile), float(r.p4_min_length_nm),
            float(r.p5_max_curvature_per_nm), float(r.p6_max_gap_nm))


def ridge_pixels(img, px_nm, fold):
    """Every centreline the filter finds, as a True/False picture on its 5.51 nm grid. Nothing
    is removed beyond the method's own fitted steps."""
    name, sigma, percentile, min_len, max_curv, max_gap = filter_parameters(fold)
    img = np.asarray(img, float)
    r = getattr(skfilters, name)(img, sigmas=[sigma / px_nm], black_ridges=True)
    z = px_nm / p3g.PX
    if abs(z - 1) >= 0.005:
        r = ndi.zoom(r, z, order=1, grid_mode=True, mode="nearest")
    ordered = np.sort(r, axis=None)
    rank = np.floor(np.searchsorted(ordered, r, side="left") / r.size * 65535).astype(np.uint16)
    data = SimpleNamespace(rank=lambda *_: rank)
    comps = p3g.components(data, name, sigma, percentile)
    return p3g.detect(comps, rank.shape, min_len, max_curv, max_gap)


def native_points(pred, shape):
    """(x, y) in native pixels of the True pixels of a 5.51 nm grid picture."""
    scale = np.array([shape[0] / pred.shape[0], shape[1] / pred.shape[1]])
    return ((np.argwhere(pred) + 0.5) * scale - 0.5)[:, ::-1]


def hybrid(img, px_nm, detector_lines, ridge_xy):
    """(polylines, share of detector positions that have a filter line on both sides)."""
    if not detector_lines or not len(ridge_xy):
        return [], float("nan")
    try:
        r = core.measure_lines(img, px_nm, detector_lines, step_nm=STEP_NM)
    except ValueError:
        return [], float("nan")
    ridges = ridge_xy * px_nm
    tree = cKDTree(ridges)
    reach = np.hypot(WINDOW_NM, HALF_STRIP_NM)
    mid = np.full((len(r["used"]), 2), np.nan)
    for k, (p, nrm) in enumerate(zip(r["xy"] * px_nm, r["normal_xy"])):
        near = tree.query_ball_point(p, reach)
        if not near:
            continue
        d = ridges[near] - p
        t, u = d @ nrm, d @ np.array([-nrm[1], nrm[0]])
        t = t[(np.abs(u) <= HALF_STRIP_NM) & (np.abs(t) >= INNER_NM) & (np.abs(t) <= WINDOW_NM)]
        if (t < 0).any() and (t > 0).any():
            mid[k] = (p + (t[t < 0].max() + t[t > 0].min()) / 2 * nrm) / px_nm
    has = np.isfinite(mid[:, 0])

    runs, cur = [], []
    for k in range(len(has)):
        joined = (cur and r["line"][k] == r["line"][cur[-1]]
                  and r["pos_um"][k] - r["pos_um"][cur[-1]] <= STEP_NM / 1000 + 1e-6)
        if has[k] and (not cur or joined):
            cur.append(k)
            continue
        if cur:
            runs.append(cur)
        cur = [k] if has[k] else []
    if cur:
        runs.append(cur)

    out = []
    for run in runs:
        p = mid[run]
        if len(run) < 2 or core.arc_length(p)[-1] < MIN_PIECE_PX:
            continue
        s = core.arc_length(p)
        t = np.r_[np.arange(0, s[-1], HAND_NM / px_nm), s[-1]]
        out.append(np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])
    return out, float(has.mean())
