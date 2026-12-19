"""Evaluation for segmentation, detection and classification.

Two levels matter:

  * pixel level   -> Dice / IoU (how well the mask overlaps)
  * object level  -> precision / recall / F1 after matching predicted objects
                     to ground-truth objects by IoU

Pixel accuracy is deliberately absent: with 1% foreground it is meaningless.
For classification, AUC is threshold-free, which is what you want when the
test prevalence may differ from training.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from skimage import measure


# ------------------------------------------------------------------- pixels
def pixel_metrics(pred_mask, true_mask, eps=1e-8):
    """Dice, IoU and pixel precision/recall for two binary masks."""
    pred = np.asarray(pred_mask).astype(bool)
    true = np.asarray(true_mask).astype(bool)

    tp = int(np.logical_and(pred, true).sum())
    fp = int(np.logical_and(pred, ~true).sum())
    fn = int(np.logical_and(~pred, true).sum())

    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "pixel_precision": float(precision),
        "pixel_recall": float(recall),
        "pixel_tp": tp,
        "pixel_fp": fp,
        "pixel_fn": fn,
    }


# ------------------------------------------------------------------ objects
def iou_matrix(pred_labels, true_labels):
    """Pairwise IoU between every predicted and ground-truth object."""
    pred_labels = np.asarray(pred_labels)
    true_labels = np.asarray(true_labels)
    pred_props = measure.regionprops(pred_labels)
    true_props = measure.regionprops(true_labels)

    ious = np.zeros((len(pred_props), len(true_props)), dtype=np.float32)
    for i, p in enumerate(pred_props):
        for j, t in enumerate(true_props):
            min_r = max(p.bbox[0], t.bbox[0])
            max_r = min(p.bbox[2], t.bbox[2])
            min_c = max(p.bbox[1], t.bbox[1])
            max_c = min(p.bbox[3], t.bbox[3])
            if min_r >= max_r or min_c >= max_c:
                continue

            sub_p = pred_labels[min_r:max_r, min_c:max_c] == p.label
            sub_t = true_labels[min_r:max_r, min_c:max_c] == t.label
            inter = int(np.logical_and(sub_p, sub_t).sum())
            union = p.area + t.area - inter
            ious[i, j] = inter / union if union else 0.0

    return ious


def object_metrics(pred_labels, true_labels, match_iou=0.5):
    """Match objects one-to-one (Hungarian) and report detection metrics."""
    pred_labels = np.asarray(pred_labels)
    true_labels = np.asarray(true_labels)
    n_pred = int(pred_labels.max())
    n_true = int(true_labels.max())

    ious = iou_matrix(pred_labels, true_labels)
    if ious.size:
        rows, cols = linear_sum_assignment(-ious)
    else:
        rows = cols = np.array([], dtype=int)

    matched = [
        (int(r), int(c), float(ious[r, c]))
        for r, c in zip(rows, cols)
        if ious[r, c] >= match_iou
    ]
    tp = len(matched)
    fp = n_pred - tp
    fn = n_true - tp

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "n_pred": n_pred,
        "n_true": n_true,
        "obj_tp": tp,
        "obj_fp": fp,
        "obj_fn": fn,
        "obj_precision": float(precision),
        "obj_recall": float(recall),
        "obj_f1": float(f1),
        "mean_matched_iou": float(np.mean([m[2] for m in matched])) if matched else 0.0,
        "count_error": n_pred - n_true,
    }


def evaluate_segmentation(pred_labels, true_labels, match_iou=0.5):
    """Pixel + object metrics in one dict."""
    pred_mask = np.asarray(pred_labels) > 0
    true_mask = np.asarray(true_labels) > 0
    return {
        **pixel_metrics(pred_mask, true_mask),
        **object_metrics(pred_labels, true_labels, match_iou),
    }


# -------------------------------------------------------------- classification
def rank_auc(y_true, y_score):
    """ROC AUC from the Mann-Whitney U statistic (ties handled by ranks)."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()

    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")

    ranks = rankdata(np.concatenate([pos, neg]))
    auc = (ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2)
    return float(auc / (pos.size * neg.size))


def macro_auc(y_true, y_score):
    """Return ``(macro_auc, per_class_auc)`` for (N,) or (N, C) labels."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    if y_true.ndim == 1:
        value = rank_auc(y_true, y_score)
        return value, [value]

    per_class = [rank_auc(y_true[:, c], y_score[:, c]) for c in range(y_true.shape[1])]
    valid = [v for v in per_class if not np.isnan(v)]
    return (float(np.mean(valid)) if valid else float("nan")), per_class


def binary_report(y_true, y_pred):
    """Sensitivity, specificity, precision and F1 for one binary label."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) else 0.0

    return {
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1": float(f1),
    }


if __name__ == "__main__":
    from skimage.draw import disk

    def two_disks(shift=0, drop=False):
        labels = np.zeros((256, 256), dtype=np.int32)
        specs = [(80, 90, 14), (170, 160, 10)]
        if drop:
            specs = specs[:1]
        for index, (cy, cx, radius) in enumerate(specs, start=1):
            rr, cc = disk((cy + shift, cx + shift), radius, shape=labels.shape)
            labels[rr, cc] = index
        return labels

    true = two_disks()
    pred = two_disks(shift=2)

    print("match:  ", evaluate_segmentation(pred, true))
    print("missing:", evaluate_segmentation(two_disks(drop=True), true)["obj_f1"])
    print("auc:    ", rank_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]))
    print("macro:  ", macro_auc(
        np.array([[0, 0], [0, 1], [1, 0], [1, 1]]),
        np.array([[0.1, 0.2], [0.4, 0.6], [0.35, 0.7], [0.8, 0.9]]),
    ))
    print("report: ", binary_report([0, 0, 1, 1], [0, 1, 0, 1]))