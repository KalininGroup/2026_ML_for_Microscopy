"""POST-HOC descriptive helpers (added after the freeze; not part of the frozen method)."""
import numpy as np
from scipy.ndimage import gaussian_filter

from . import core
from atoms_challenge.metrics import match_coordinates  # noqa: E402

GT_TOL = 2.0
ROI_MARGIN_PX = 4  # symmetric border ROI: = detector min_distance (>= centroid half-window 2 + 2 px tolerance)


def official_noise(image):
    """Exact re-statement of the starter's noise estimate (baseline.py:13-14, 36-37) plus
    the fraction of pixels whose residual equals the median residual exactly."""
    image = np.asarray(image, float)
    lo, hi = np.percentile(image, [1, 99])
    scaled = (image - lo) / max(hi - lo, 1e-12)
    residual = scaled - gaussian_filter(scaled, 1)
    med = np.median(residual)
    noise = float(np.median(np.abs(residual - med)) / 0.6745)
    return {"noise": noise, "frac_residual_equal_median": float(np.mean(residual == med)),
            "frac_pixels_at_min": float(np.mean(image == image.min())),
            "frac_scaled_le_0": float(np.mean(scaled <= 0))}


def column_arrays(views, match, truth):
    """Per-view arrays: is_tp (vs reference, official matcher), cross-view matched flag,
    cross-view displacement (nan if single-view), reference error (nan if FP)."""
    pairs, dist, _, _ = match
    out = {}
    for v, col in (("raw", 0), ("gaussian", 1)):
        xy = views[v]["xy"]
        tp = np.zeros(len(xy), bool); err = np.full(len(xy), np.nan)
        if len(xy) and len(truth):
            p, d = match_coordinates(xy, truth, GT_TOL)
            tp[p[:, 0]] = True; err[p[:, 0]] = d
        disp = np.full(len(xy), np.nan)
        disp[pairs[:, col]] = dist
        out[v] = {"is_tp": tp, "matched": ~np.isnan(disp), "disp": disp, "err": err}
    return out


def auroc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie) via ranks (Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def column_summary(acc):
    """acc: {view: {key: concatenated arrays}} -> FP discrimination by cross-view status."""
    res = {}
    for v, a in acc.items():
        tp, m, d, e = a["is_tp"], a["matched"], a["disp"], a["err"]
        fp = ~tp
        unrel = np.where(m, 1 - core.column_stability(np.nan_to_num(d)), 1.0)  # single-view -> 1
        r = {"n": int(len(tp)), "fp": int(fp.sum()),
             "fp_rate_matched": float(fp[m].mean()) if m.any() else None,
             "fp_rate_single_view": float(fp[~m].mean()) if (~m).any() else None,
             "n_single_view": int((~m).sum()),
             "single_view_flag_precision_for_fp": float(fp[~m].mean()) if (~m).any() else None,
             "single_view_flag_recall_of_fp": float((fp & ~m).sum() / fp.sum()) if fp.any() else None,
             "auroc_fp_single_view_flag": auroc((~m)[fp].astype(float), (~m)[tp].astype(float)),
             "auroc_fp_instability(1-exp(-d/tau), single=1)": auroc(unrel[fp], unrel[tp])}
        mt = m & tp
        if mt.sum() >= 3:
            from scipy.stats import spearmanr
            r["matched_tp_spearman_disp_vs_ref_error"] = float(spearmanr(d[mt], e[mt]).statistic)
            r["matched_tp_mean_ref_error_stable(d<=tau)"] = float(e[mt & (d <= core.TAU)].mean())
            r["matched_tp_mean_ref_error_unstable(d>tau)"] = float(e[mt & (d > core.TAU)].mean()) if (mt & (d > core.TAU)).any() else None
        res[v] = r
    return res


def roi(xy, shape, m=ROI_MARGIN_PX):
    xy = np.asarray(xy, float).reshape(-1, 2)
    h, w = shape
    keep = (xy[:, 0] >= m) & (xy[:, 0] <= w - 1 - m) & (xy[:, 1] >= m) & (xy[:, 1] <= h - 1 - m)
    return xy[keep]
