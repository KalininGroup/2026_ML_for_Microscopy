# Author: William W. Hyatt II

"""Separate the curves we can accept automatically from those that need review."""

import numpy as np


POLICIES = ("standard", "strict")
LIMIT = 10


def classify(gap_samples, xgb_width, policy="standard"):
    """Flag large differences between models and, in strict mode, wide XGBoost ranges."""
    if policy not in POLICIES:
        raise ValueError("Choose standard or strict for review_policy")
    gap = np.asarray(gap_samples)
    if gap.dtype.kind not in "iu" or np.any(gap < 0):
        raise ValueError("Expected a nonnegative integer gap in samples")
    disagree = gap > LIMIT
    wide = np.zeros_like(disagree)
    if policy == "strict":
        width = np.asarray(xgb_width)
        if width.shape != gap.shape or width.dtype.kind not in "iu" or np.any(width < 0):
            raise ValueError("Strict review requires one nonnegative integer xgb_width per curve")
        wide = width > LIMIT
    review = disagree | wide
    reason = np.where(disagree, np.where(wide, "gap+width", "gap"),
                      np.where(wide, "width", "none"))
    if gap.ndim == 0:
        return bool(review), reason.item()
    return review, reason
