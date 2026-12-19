"""Pixel-level segmentation of the basal lamina, built from the measured boundaries.

The band a user paints (or a detector predicts) only says roughly where the lamina runs. After measuring,
the two boundaries are known at every resolved point, and the area between them is the lamina itself. That
area is the segmentation written out here:

    255  basal lamina, between two measured boundaries
    128  traced, but the boundaries could not be made out there (drawn at the width of the input band)
      0  everything else
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

MEASURED, UNCLEAR = 255, 128


def refined_mask(res, shape=None) -> np.ndarray:
    H, W = shape or res.shape
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    px = res.px_nm
    for rb in res.ribbons:
        p = rb.path
        x, y = p.yx[:, 1], p.yx[:, 0]
        width = max(1, int(round(2.0 * float(np.median(p.half_width_nm)) / px)))
        unclear = ~rb.resolved & rb.valid
        idx = np.nonzero(unclear[:-1] & unclear[1:])[0]
        for i in idx:
            d.line([(x[i], y[i]), (x[i + 1], y[i + 1])], fill=UNCLEAR, width=width)
    for rb in res.ribbons:
        p = rb.path
        left, right = np.nan_to_num(rb.left_nm) / px, np.nan_to_num(rb.right_nm) / px
        lx, ly = p.yx[:, 1] + p.normal[:, 1] * left, p.yx[:, 0] + p.normal[:, 0] * left
        rx, ry = p.yx[:, 1] + p.normal[:, 1] * right, p.yx[:, 0] + p.normal[:, 0] * right
        ok = rb.resolved
        for i in np.nonzero(ok[:-1] & ok[1:])[0]:
            d.polygon([(lx[i], ly[i]), (lx[i + 1], ly[i + 1]), (rx[i + 1], ry[i + 1]), (rx[i], ry[i])], fill=MEASURED)
    return np.asarray(img)


def segmentation_stats(seg: np.ndarray, px_nm: float) -> dict:
    a = px_nm * px_nm / 1e6
    return {"area_measured_um2": float((seg == MEASURED).sum() * a), "area_unclear_um2": float((seg == UNCLEAR).sum() * a),
            "image_share_pct": float(100.0 * (seg > 0).mean())}


def mask_agreement(pred: np.ndarray, ref: np.ndarray, px_nm: float, tol_nm: float = 50.0) -> dict:
    """How well two masks mark the same membranes. Centre-line recall and precision within a tolerance in nm
    are the meaningful numbers for thin bands; Dice mostly reflects how wide each band was drawn."""
    from .trace import skeletonize
    pred, ref = np.asarray(pred) > 0, np.asarray(ref) > 0
    sp, sr = skeletonize(pred), skeletonize(ref)
    tol = tol_nm / px_nm
    rec = float((ndi.distance_transform_edt(~sp)[sr] <= tol).mean()) if sp.any() and sr.any() else 0.0
    pre = float((ndi.distance_transform_edt(~sr)[sp] <= tol).mean()) if sp.any() and sr.any() else 0.0
    inter = float((pred & ref).sum())
    return {"centreline_recall": rec, "centreline_precision": pre,
            "centreline_f1": 2 * rec * pre / max(rec + pre, 1e-9),
            "dice": 2 * inter / max(float(pred.sum() + ref.sum()), 1.0), "tolerance_nm": tol_nm}
