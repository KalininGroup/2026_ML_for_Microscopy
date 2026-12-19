"""Instrument kind (detector / drift / optics) + onset frame. Runs only on cases the main LR calls 'instrument'.

Kind: ONE 3-class softmax logistic regression (L2, C = 0.3, balanced class weights) on 10 physics features,
trained on the simulated instrument cases (truth from truth_details.csv: hot_pixels/column -> detector,
drift -> drift, focus/astigmatism -> optics). Each feature: signed log  sign(x) log(1+|x|), median-filled,
minus the training median, divided by the training IQR, clipped to +-8.
Onset: a rule per kind (teammate's CisTem rules, unchanged):
  detector -> first frame where the hot-pixel or bad-column count jumps up and stays up
  drift    -> first frame pair where the image leaves the stage log (correlation gain > 0.7)
  optics   -> step position (BIC: flat vs step vs line) of the cumulative Poisson-normalised frame-to-frame change
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

FEATURES = ["D_hot_jump", "D_col_jump", "D_camera_fixed",            # detector
            "P_drift_gain_max", "P_imgonly_resid_nm_max", "T_loss_step",  # drift / general change
            "R_osc0_max", "R_oscpair_max",                             # Thon rings (focus)
            "E2_0max", "E2_pairmax"]                                   # ellipse (astigmatism)
TRUE_KIND = {"hot_pixels": "detector", "column": "detector", "drift": "drift", "focus": "optics", "astigmatism": "optics"}


def _f(r, k):
    v = r.get(k, "")
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


class KindModel:
    def __init__(self, C=0.3, features=FEATURES):
        self.C, self.features = C, list(features)

    def _Z(self, rows):
        X = slog(np.array([[_f(r, k) for k in self.features] for r in rows], float))
        X = np.where(np.isnan(X), self.med, X)
        return np.clip((X - self.med) / self.scale, -8, 8)

    def fit(self, rows):
        X = slog(np.array([[_f(r, k) for k in self.features] for r in rows], float))
        self.med = np.nanmedian(X, 0)
        q75, q25 = np.nanpercentile(X, 75, 0), np.nanpercentile(X, 25, 0)
        sd = np.nanstd(X, 0)
        self.scale = np.where(q75 - q25 > 0, q75 - q25, np.where(sd > 0, sd, 1.0))
        y = [TRUE_KIND[r["artifact"]] for r in rows]
        self.lr = LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000).fit(self._Z(rows), y)
        self.classes = list(self.lr.classes_)
        return self

    def predict(self, rows):
        P = self.lr.predict_proba(self._Z(rows))
        return [self.classes[i] for i in P.argmax(1)], P

    def to_json(self):
        return dict(features=self.features, classes=self.classes, C=self.C, median=self.med.tolist(),
                    iqr_scale=self.scale.tolist(), intercept=self.lr.intercept_.tolist(),
                    weights={c: dict(zip(self.features, w.tolist())) for c, w in zip(self.classes, self.lr.coef_)})


def onset_frame(r, kind):
    def pos(k):
        v = _f(r, k)
        return int(v) if np.isfinite(v) and v > 0 else -1
    det = [pos(o) for o, j in (("D_hot_onset", "D_hot_jump"), ("D_col_onset", "D_col_jump")) if _f(r, j) > 0]
    det = min([v for v in det if v > 0], default=-1)
    cum = pos("O_cum_onset_best")
    if kind == "detector":
        return det if det > 0 else cum
    if kind == "drift":
        d = pos("P_drift_onset")
        return d if d > 0 else cum
    return cum
