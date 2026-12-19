"""Segmentation metrics for thin structures."""

import numpy as np
from skimage.morphology import skeletonize


def segmentation_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Compare a predicted mask with the expert mask. `true` must not be empty.

    line_precision: share of the predicted centre line inside the expert mask ("marks that are right" in the README).
    line_recall: share of the expert centre line inside the predicted mask ("membrane found").
    """
    overlap = (pred & true).sum()
    pred_line, true_line = skeletonize(pred), skeletonize(true)
    precision = true[pred_line].mean() if pred_line.any() else 0.0
    recall = pred[true_line].mean()
    return {
        "dice": float(2 * overlap / (pred.sum() + true.sum())),
        "iou": float(overlap / (pred | true).sum()),
        "line_precision": float(precision),
        "line_recall": float(recall),
        "cldice": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
    }
