"""FROZEN scoring. Everyone measures the same way. Pixels == 255 are ignored."""
import numpy as np

IGNORE = 255


def confusion(pred, target, n_classes=2):
    keep = target != IGNORE
    t, p = target[keep].astype(np.int64), pred[keep].astype(np.int64)
    return np.bincount(n_classes * t + p, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def martensite_fraction(mask):
    keep = mask != IGNORE
    return float((mask[keep] == 1).mean()) if keep.any() else float("nan")


def score(preds, targets):
    """preds/targets: lists of HxW arrays (0/1 preds, 0/1/255 targets).
    Returns pixel-pooled IoU/precision/recall + per-image martensite fraction error (percentage points)."""
    cm = sum(confusion(p, t) for p, t in zip(preds, targets))
    out = {}
    for c, name in [(0, "ferrite"), (1, "martensite")]:
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]
        out[f"iou_{name}"] = float(tp / max(tp + fp + fn, 1))
        out[f"precision_{name}"] = float(tp / max(tp + fp, 1))
        out[f"recall_{name}"] = float(tp / max(tp + fn, 1))
    out["miou"] = (out["iou_ferrite"] + out["iou_martensite"]) / 2
    out["pixel_acc"] = float(np.trace(cm) / max(cm.sum(), 1))
    # phase fraction is measured on labelled pixels only, for prediction and truth alike
    err = [100 * (martensite_fraction(np.where(t == IGNORE, IGNORE, p)) - martensite_fraction(t))
           for p, t in zip(preds, targets)]
    out["frac_err_pp_mean_signed"] = float(np.mean(err))
    out["frac_err_pp_mae"] = float(np.mean(np.abs(err)))
    out["per_image_frac_err_pp"] = [round(float(e), 3) for e in err]
    return out
