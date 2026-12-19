"""Tolerance-tied risk model: P(|error| > 5 pp | features of the image in hand, acquisition settings).

Two declared feature sets (no more):
  R1 (small):  kV indicators, bracket width, 2-class separation D2, noise-normalised eta
  R2 (larger): R1 + dark-class spread, Otsu separability, scale instability, estimated fraction
Logistic regression, standardised features, L2 (C=0.5). Fitted on training units only.
Acceptance threshold alpha: chosen on training by inner cross-fitting (inner folds by specimen) as the
largest risk cut-off whose inner wrong-stop rate among accepted is <= TARGET (declared: 10%).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

TARGET = 0.10
TOL = 5.0


def feats(u, view, s, est, which):
    v = u[view]
    x = [u["voltage"] == 5000, u["voltage"] == 10000,
         (v[f"G{s}"] - v[f"T3_{s}"]) * 100, v[f"D2_{s}"], v[f"eta_{s}"]]
    if which == "R2":
        x += [v["spread"], v[f"sep_{s}"], v["scale"] * 100, est * 100]
    return np.array(x, dtype=float)


class Risk:
    def __init__(self, which="R1", view="low"):
        self.which, self.view = which, view

    def fit(self, units, est_fn, s):
        X = np.array([feats(u, self.view, s, est_fn(u), self.which) for u in units])
        y = np.array([abs(est_fn(u) - u["ref"]) * 100 > TOL for u in units])
        self.s, self.est_fn = s, est_fn
        self.sc = StandardScaler().fit(X)
        if y.all() or (~y).all():
            self.const = float(y.mean()); return self
        self.const = None
        self.m = LogisticRegression(C=0.5, max_iter=1000).fit(self.sc.transform(X), y)
        return self

    def predict(self, units):
        if self.const is not None:
            return np.full(len(units), self.const)
        X = np.array([feats(u, self.view, self.s, self.est_fn(u), self.which) for u in units])
        return self.m.predict_proba(self.sc.transform(X))[:, 1]


def choose_alpha(units, make_risk, est_fn_for, target=TARGET):
    """Inner cross-fit by specimen: collect out-of-fold risks, pick largest alpha with wrong rate <= target."""
    specs = sorted({u["specimen"] for u in units})
    r, y = [], []
    for s in specs:
        tr = [u for u in units if u["specimen"] != s]; te = [u for u in units if u["specimen"] == s]
        if not tr or not te:
            continue
        rk, est = make_risk(tr)
        r += list(rk.predict(te)); y += [abs(est(u) - u["ref"]) * 100 > TOL for u in te]
    r, y = np.array(r), np.array(y)
    best = 0.0
    for a in np.unique(r):
        acc = r <= a
        if acc.sum() >= 3 and y[acc].mean() <= target:
            best = max(best, float(a))
    return best
