"""Scores and error maps for every track (T2; R11, R12, R13).

Pixels labelled IGNORE (255) in the ground truth are left out of every number.
IoU, precision and recall are pooled over all pixels of all images (micro), not
averaged per image, so large and small images weigh by their pixel count.
Fractions are 2-D area fractions of the valid (non-ignored) pixels, in percentage
points; in a two-phase image the ferrite error is the martensite error negated.
"""

import numpy as np
from scipy import ndimage

try:  # not via _deps: _deps imports this module, and the cycle would make it pick the stub
    from mh3.labels import FERRITE, IGNORE, MARTENSITE
except ImportError:  # until T1 (mh3/labels.py) is on dev
    from mh3._stubs import FERRITE, IGNORE, MARTENSITE

SMALL_REGION_PX = 200   # a martensite region below this area counts as small (~0.2 µm² at 32 px/µm)
BOUNDARY_PX = 2         # pixels within this distance of a ground-truth phase boundary form the boundary band


def _frac(mask, valid):
    n = valid.sum()
    return float((mask[valid] == MARTENSITE).sum() / n) if n else float("nan")


def _regions(gt, pred, valid):
    """Small ground-truth martensite regions, and how many the prediction missed (< half found).
    Also predicted martensite regions with less than half real martensite (false regions)."""
    t, p = (gt == MARTENSITE) & valid, (pred == MARTENSITE) & valid
    lab, n = ndimage.label(t)
    small = missed = 0
    if n:
        area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        hit = np.bincount(lab.ravel(), weights=p.ravel(), minlength=n + 1)[1:]
        is_small = area < SMALL_REGION_PX
        small = int(is_small.sum())
        missed = int((is_small & (hit < area / 2)).sum())
    lab, n = ndimage.label(p)
    false = 0
    if n:
        area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        real = np.bincount(lab.ravel(), weights=t.ravel(), minlength=n + 1)[1:]
        false = int((real < area / 2).sum())
    return small, missed, false


def _boundary_band(gt, valid):
    """Valid pixels within BOUNDARY_PX of a place where ferrite touches martensite."""
    m = gt == MARTENSITE
    f = gt == FERRITE
    grow = np.ones((2 * BOUNDARY_PX + 1,) * 2, bool)
    return ndimage.binary_dilation(m, grow) & ndimage.binary_dilation(f, grow) & valid


def score_set(preds, gts):
    """preds, gts: {id: HxW uint8 label map}. Returns the score dict every track logs."""
    tp = np.zeros(2, np.int64)
    fp = np.zeros(2, np.int64)
    fn = np.zeros(2, np.int64)
    band_px = band_err = inner_px = inner_err = 0
    small = missed = false = 0
    per_image, errs = [], []
    for sid in sorted(gts, key=str):
        gt, pred = gts[sid], preds[sid]
        valid = gt != IGNORE
        for c in (FERRITE, MARTENSITE):
            p, t = (pred == c) & valid, (gt == c) & valid
            tp[c] += int((p & t).sum())
            fp[c] += int((p & ~t).sum())
            fn[c] += int((~p & t).sum())
        p, t = (pred == MARTENSITE) & valid, (gt == MARTENSITE) & valid
        u = int((p | t).sum())
        iou_m = float((p & t).sum() / u) if t.any() else float("nan")
        fp_, fg = _frac(pred, valid), _frac(gt, valid)
        per_image.append({"id": sid, "iou_martensite": iou_m, "frac_pred": fp_, "frac_gt": fg})
        if not (np.isnan(fp_) or np.isnan(fg)):
            errs.append(100.0 * (fp_ - fg))

        wrong = (pred != gt) & valid
        band = _boundary_band(gt, valid)
        band_px += int(band.sum())
        band_err += int((wrong & band).sum())
        inner_px += int((valid & ~band).sum())
        inner_err += int((wrong & ~band).sum())
        s, m, f = _regions(gt, pred, valid)
        small, missed, false = small + s, missed + m, false + f

    iou = tp / np.maximum(tp + fp + fn, 1)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / np.maximum(tp + fn, 1)
    err = float(np.mean(errs)) if errs else float("nan")
    mae = float(np.mean(np.abs(errs))) if errs else float("nan")
    return {
        "iou_ferrite": float(iou[FERRITE]),
        "iou_martensite": float(iou[MARTENSITE]),
        "miou": float(iou.mean()),
        "precision_martensite": float(prec[MARTENSITE]),
        "recall_martensite": float(rec[MARTENSITE]),
        "precision_ferrite": float(prec[FERRITE]),
        "recall_ferrite": float(rec[FERRITE]),
        "frac_err_pp": err,                 # martensite, signed: + means too much martensite
        "frac_mae_pp": mae,                 # martensite, mean absolute
        "frac_err_pp_ferrite": -err,
        "frac_mae_pp_ferrite": mae,
        "boundary_err_rate": band_err / max(band_px, 1),    # error rate inside the boundary band
        "interior_err_rate": inner_err / max(inner_px, 1),  # error rate everywhere else
        "boundary_share_of_errors": band_err / max(band_err + inner_err, 1),
        "small_regions": small,             # small ground-truth martensite regions
        "small_regions_missed": missed,     # ... of which the prediction found less than half
        "false_regions": false,             # predicted martensite regions that are mostly ferrite
        "n_images": len(gts),
        "per_image": per_image,
    }


def error_map(image, pred, gt):
    """RGB picture: the SEM image in gray; red = missed martensite, blue = false martensite,
    yellow = ignored pixels."""
    rgb = np.repeat(image[..., None], 3, axis=2).astype(np.uint8)
    rgb[(gt == MARTENSITE) & (pred != MARTENSITE)] = (255, 0, 0)
    rgb[(gt == FERRITE) & (pred == MARTENSITE)] = (0, 0, 255)
    rgb[gt == IGNORE] = (255, 255, 0)
    return rgb
