"""Column-level probability model, isotonic calibration and image-level expected F1.

Everything here is fitted on the ladder VALIDATION split only, with grouped (base-scene)
cross-validation so that calibration is assessed out-of-fold and noise variants of one
scene never sit on both sides of a fold.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold


def make_classifier(seed=0):
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, random_state=seed,
    )


def oof_scores(X, y, groups, n_splits=5, seed=0, feature_idx=None):
    """Out-of-fold raw classifier scores with grouped CV."""
    Xs = X if feature_idx is None else X[:, feature_idx]
    s = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits).split(Xs, y, groups):
        clf = make_classifier(seed).fit(Xs[tr], y[tr])
        s[te] = clf.predict_proba(Xs[te])[:, 1]
    return s


class ColumnTrustModel:
    """Gradient-boosted P(true column | features) + isotonic recalibration."""

    def __init__(self, feature_idx=None, seed=0):
        self.feature_idx = feature_idx
        self.seed = seed

    def fit(self, X, y, groups, n_splits=5):
        Xs = X if self.feature_idx is None else X[:, self.feature_idx]
        self.oof_raw = oof_scores(X, y, groups, n_splits, self.seed, self.feature_idx)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(self.oof_raw, y)
        self.oof = self.iso.predict(self.oof_raw)
        self.clf = make_classifier(self.seed).fit(Xs, y)
        return self

    def predict(self, X):
        Xs = X if self.feature_idx is None else X[:, self.feature_idx]
        return self.iso.predict(self.clf.predict_proba(Xs)[:, 1])


def expected_f1(p, keep):
    """Expected image F1 from calibrated column probabilities.

    Kept candidates contribute expected TP=sum p and FP=sum(1-p); rejected candidates
    contribute expected FN=sum p (true columns we threw away). Columns that never became
    candidates are not modelled, so this is an optimistic estimate; it is recalibrated
    against observed F1 on validation (isotonic) before use as image confidence.
    """
    p = np.asarray(p, float)
    keep = np.asarray(keep, bool)
    tp = p[keep].sum()
    fp = (1 - p[keep]).sum()
    fn = p[~keep].sum()
    den = 2 * tp + fp + fn
    return float(2 * tp / den) if den > 0 else 1.0


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability_table(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [
        (float(p[idx == b].mean()), float(y[idx == b].mean()), int((idx == b).sum()))
        for b in range(bins) if (idx == b).any()
    ]
