"""Evaluation: the starter's official metrics, error attribution, threshold-free precision-recall
and scene-level bootstrap."""

import numpy as np
import pandas as pd

from atoms_challenge.metrics import localization_metrics, match_coordinates

from . import config

TOL = config.TOLERANCE


def metrics(pred, ref):
    """Official per-image metrics (one-to-one matching, 2 px tolerance)."""
    return localization_metrics(np.asarray(pred, float).reshape(-1, 2),
                                np.asarray(ref, float).reshape(-1, 2), TOL)


def agreement_f1(a, b):
    """F1 between two detection sets, without ground truth."""
    a, b = np.asarray(a, float).reshape(-1, 2), np.asarray(b, float).reshape(-1, 2)
    if not len(a) and not len(b):
        return 1.0
    pairs, _ = match_coordinates(a, b, TOL)
    return 2 * len(pairs) / (len(a) + len(b))


def matched_index(pred, ref):
    """For each reference: index of its matched prediction or -1; and the converse."""
    pred = np.asarray(pred, float).reshape(-1, 2)
    ref = np.asarray(ref, float).reshape(-1, 2)
    r2p, p2r = np.full(len(ref), -1), np.full(len(pred), -1)
    if len(pred) and len(ref):
        pairs, _ = match_coordinates(pred, ref, TOL)
        r2p[pairs[:, 1]] = pairs[:, 0]
        p2r[pairs[:, 0]] = pairs[:, 1]
    return r2p, p2r


def pr_curve(items, thresholds):
    """items: list of (candidate xy, candidate score, reference xy).

    Returns precision, recall and F1 of the pooled counts at every score threshold."""
    rows = []
    for t in thresholds:
        tp = fp = fn = 0
        for xy, sc, ref in items:
            m = metrics(xy[sc >= t], ref)
            tp, fp, fn = tp + m["tp"], fp + m["fp"], fn + m["fn"]
        rows.append(dict(threshold=t, precision=tp / (tp + fp) if tp + fp else 1.0,
                         recall=tp / (tp + fn) if tp + fn else 1.0,
                         f1=2 * tp / max(2 * tp + fp + fn, 1)))
    return pd.DataFrame(rows).sort_values("recall")


def average_precision(pr):
    """Step-wise AP: sum of (R_i - R_{i-1}) x max(P_j, j >= i)."""
    df = pr.sort_values("recall").reset_index(drop=True)
    prec = np.maximum.accumulate(df["precision"].values[::-1])[::-1]
    rec = np.concatenate([[0.0], df["recall"].values])
    return float(np.sum(np.diff(rec) * prec))


ATTRIBUTION_KEYS = ("detector_limit", "lost_to_noise", "rescued", "destroyed", "found_both",
                    "shifted", "improved", "invented", "fp_removed", "fp_raw", "fp_enhanced")


def attribution(ref, det0, det_raw, det_enh, shift_px=0.5):
    """Label every reference column and every false detection.

    det0: detections of the same detector on the highest-signal variant (level 0) of the scene.
    detector_limit: missed on level 0, raw and enhanced; lost_to_noise: found on level 0 only;
    rescued: missed on raw, found after enhancement; destroyed: found on raw, missed after;
    shifted / improved: found on both, error grows / shrinks by more than `shift_px`;
    invented: enhanced false detection with no raw detection nearby;
    fp_removed: raw false detection with no enhanced detection nearby."""
    ref = np.asarray(ref, float).reshape(-1, 2)
    r0, _ = matched_index(det0, ref)
    rr, prr = matched_index(det_raw, ref)
    re, pre = matched_index(det_enh, ref)
    f0, fr, fe = r0 >= 0, rr >= 0, re >= 0
    out = dict(detector_limit=int(np.sum(~f0 & ~fr & ~fe)), lost_to_noise=int(np.sum(f0 & ~fr & ~fe)),
               rescued=int(np.sum(~fr & fe)), destroyed=int(np.sum(fr & ~fe)),
               found_both=int(np.sum(fr & fe)), shifted=0, improved=0)
    both = fr & fe
    if both.any():
        er = np.linalg.norm(np.asarray(det_raw)[rr[both]] - ref[both], axis=1)
        ee = np.linalg.norm(np.asarray(det_enh)[re[both]] - ref[both], axis=1)
        out["shifted"] = int(np.sum(ee - er > shift_px))
        out["improved"] = int(np.sum(er - ee > shift_px))
    fp_raw = np.asarray(det_raw, float).reshape(-1, 2)[prr < 0]
    fp_enh = np.asarray(det_enh, float).reshape(-1, 2)[pre < 0]
    out["invented"] = _count_far(fp_enh, det_raw)
    out["fp_removed"] = _count_far(fp_raw, det_enh)
    out["fp_raw"], out["fp_enhanced"] = len(fp_raw), len(fp_enh)
    return out


def _count_far(pts, others):
    pts = np.asarray(pts, float).reshape(-1, 2)
    others = np.asarray(others, float).reshape(-1, 2)
    if not len(pts):
        return 0
    if not len(others):
        return len(pts)
    d = np.min(np.linalg.norm(pts[:, None] - others[None], axis=2), axis=1)
    return int(np.sum(d > TOL))


def pooled_f1(df):
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def pooled_precision(df):
    return df.tp.sum() / max(df.tp.sum() + df.fp.sum(), 1)


def pooled_recall(df):
    return df.tp.sum() / max(df.tp.sum() + df.fn.sum(), 1)


def pooled_err(df):
    return df.matched_distance_sum_px.sum() / max(df.tp.sum(), 1)


def bootstrap_groups(df, stat, group="group_id", n=1000, seed=0):
    """95 % percentile interval resampling whole groups (all variants of a scene together)."""
    rng = np.random.default_rng(seed)
    groups = df[group].unique()
    idx = {g: np.where(df[group].values == g)[0] for g in groups}
    vals = []
    for _ in range(n):
        pick = rng.choice(groups, len(groups), replace=True)
        vals.append(stat(df.iloc[np.concatenate([idx[g] for g in pick])]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
