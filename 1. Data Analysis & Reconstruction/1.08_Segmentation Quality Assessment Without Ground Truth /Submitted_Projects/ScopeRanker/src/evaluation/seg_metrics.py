"""Evaluation-only metrics against ground truth. Never import these from inference code paths."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from ..quality_metrics.structural import boundary_of
from ..quality_metrics.agreement import dice, iou


def precision_recall(p, g):
    tp = (p & g).sum()
    return (float(tp / p.sum()) if p.sum() else 0.0, float(tp / g.sum()) if g.sum() else 0.0)


def boundary_f1(p, g, tol=2.0):
    bp, bg = boundary_of(p), boundary_of(g)
    if not bp.any() or not bg.any():
        return 1.0 if not bp.any() and not bg.any() else 0.0
    dg = ndi.distance_transform_edt(~bg)
    dp = ndi.distance_transform_edt(~bp)
    prec = (dg[bp] <= tol).mean()
    rec = (dp[bg] <= tol).mean()
    return float(2 * prec * rec / (prec + rec)) if prec + rec > 0 else 0.0


def hausdorff(p, g, pct=95):
    bp, bg = boundary_of(p), boundary_of(g)
    if not bp.any() or not bg.any():
        return float("nan")
    d1 = ndi.distance_transform_edt(~bg)[bp]
    d2 = ndi.distance_transform_edt(~bp)[bg]
    return float(max(np.percentile(d1, pct), np.percentile(d2, pct)))


def all_metrics(p, g):
    pr, rc = precision_recall(p, g)
    return {"dice": dice(p, g), "iou": iou(p, g), "precision": pr, "recall": rc,
            "boundary_f1": boundary_f1(p, g), "hausdorff95": hausdorff(p, g)}
