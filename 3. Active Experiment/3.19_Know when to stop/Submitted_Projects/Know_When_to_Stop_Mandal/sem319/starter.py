"""Numerical helpers from DL4EM reliable_sem, revision 9521d94.
Copyright (c) 2026 MicHack3 challenge contributors. See docs/licenses/DL4EM.txt.
"""

import numpy as np


def normalize(image):
    a = np.asarray(image, dtype=float)
    low, high = np.percentile(a, [1, 99])
    return np.clip((a - low) / max(high - low, 1e-6), 0, 1)


def otsu(image):
    counts, edges = np.histogram(image, bins=128, range=(0, 1))
    centers = (edges[1:] + edges[:-1]) / 2
    p = counts / counts.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * centers)
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(centers[np.argmax(between)])


def iou(prediction, truth):
    union = np.count_nonzero(prediction | truth)
    return float(np.count_nonzero(prediction & truth) / union) if union else 1.0
