"""Dice, true quality against ground truth, and Spearman correlation."""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .preprocessing.masks import read_mask


# --------------------------------------------------------------------------
# Evaluation and training data
# --------------------------------------------------------------------------
def dice(a, b):
    return 2 * np.count_nonzero(a & b) / max(1, np.count_nonzero(a) + np.count_nonzero(b))


def object_f1(mask, truth):
    """F1 over 26-connected objects. A found object matches a true one when
    their IoU is above 0.5 (each can then match at most one)."""
    full = np.ones((3, 3, 3), bool)
    found, n_found = ndi.label(mask, full)
    true, n_true = ndi.label(truth, full)
    if n_found + n_true == 0:
        return np.nan
    both = (found > 0) & (true > 0)
    pairs, shared = np.unique(np.stack([found[both], true[both]]), axis=1, return_counts=True)
    union = (np.bincount(found.ravel())[pairs[0]] + np.bincount(true.ravel())[pairs[1]] - shared)
    return 2 * int((shared / union > 0.5).sum()) / (n_found + n_true)


def true_quality(volumes, objects=False):
    """Dice of every candidate against its ground truth; with objects=True
    also the per-object F1 (vesicles)."""
    rows = []
    for v, d in volumes.items():
        gt = read_mask(d["gt"])
        for f in d["candidates"]:
            mask = read_mask(f)
            row = {"file": f.name, "dice": dice(mask, gt)}
            if objects:
                row["object_f1"] = object_f1(mask, gt)
            rows.append(row)
    return pd.DataFrame(rows)


def spearman(a, b):
    return pd.Series(np.asarray(a)).rank().corr(pd.Series(np.asarray(b)).rank())
