"""Image and column confidence: features, calibrated models and a one-sided domain guard.

Image confidence (`image_confidence` in the contract) is the calibrated probability that the
image meets the *official* criterion, F1 >= 0.8. Two estimators target that same event:
* "classifier": logistic regression on dimensionless features, isotonic recalibration of
  scene-grouped out-of-fold scores; used when development data hold enough failures;
* "f1-regression": ridge regression of logit(F1), and the probability that the predicted value
  plus an out-of-fold residual exceeds logit(0.8) (a conformal predictive distribution); used
  when failures are too rare to train a classifier, so the probability still refers to F1 >= 0.8.

Column confidence: shallow gradient boosting + isotonic recalibration gives P(true column);
a 90 % quantile regression of the position error, scaled by split-conformal calibration on
held-out scenes, gives a per-column error bound.

Domain guard: one-sided. An image is flagged only when it is *harder* than development data
(noise above the development 99th percentile, or spacing or contrast below the 1st percentile);
its confidence is then capped. Images that are cleaner than development data are reported but
not penalised: being easier is not a reason to distrust a measurement.

All models are fitted on dev-calib scenes only, then frozen.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .enhance import noise_sigma, normalize
from .lattice import estimate_spacing, lattice_residual, nn_distances

IMG_FEATS = ["agree_raw", "stab_flip", "stab_renoise", "consensus", "log_count_ratio", "nn_cv",
             "crowd", "snr", "noise"]
COL_FEATS = ["prom", "prom_rel", "freq", "spread", "nn_ratio", "lat_res", "border", "lr_raw",
             "in_raw"]


# ---------- raw-image descriptors and the domain guard ----------
def raw_descriptors(img):
    x = normalize(img)
    s = noise_sigma(x)
    p5, p50, p95 = np.percentile(x, [5, 50, 95])
    return dict(noise=s, a_raw=estimate_spacing(x), bg_p5=p5, med=p50, p95=p95,
                contrast=(p95 - p5) / max(s, 1e-6))


# (descriptor, direction in which the image becomes harder)
HARDER = (("noise", +1), ("a_raw", -1), ("contrast", -1))


class DomainGuard:
    """One-sided out-of-domain test on raw-image descriptors."""

    def fit(self, desc):
        q = config.DOMAIN_QUANTILE
        self.limits = {}
        for k, sign in HARDER:
            v = desc[k].values
            self.limits[k] = (float(np.quantile(v, q if sign > 0 else 1 - q)),
                              float(np.quantile(v, 1 - q if sign > 0 else q)))
        return self

    def flags(self, desc):
        """`harder` (penalised) and `easier` (reported only) flags, with the offending features."""
        harder = np.zeros(len(desc), bool)
        easier = np.zeros(len(desc), bool)
        why = [[] for _ in range(len(desc))]
        for k, sign in HARDER:
            hard_lim, easy_lim = self.limits[k]
            v = desc[k].values
            h = v > hard_lim if sign > 0 else v < hard_lim
            e = v < easy_lim if sign > 0 else v > easy_lim
            harder |= h
            easier |= e
            for i in np.where(h)[0]:
                why[i].append(k)
        return pd.DataFrame({"image_id": desc.image_id.values, "harder_than_dev": harder,
                             "easier_than_dev": easier, "harder_features": [",".join(w) for w in why]})

    @staticmethod
    def apply(conf, harder):
        return np.where(harder, np.minimum(conf, config.DOMAIN_CAP), conf)


# ---------- image confidence ----------
def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class ImageConfidence:
    """Calibrated P(F1 >= fail_f1) for an image (see the module docstring)."""

    def __init__(self, feats=IMG_FEATS, fail_f1=None):
        self.feats = list(feats)
        self.fail_f1 = config.FAIL_F1 if fail_f1 is None else fail_f1

    def _clf(self):
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))

    def _reg(self):
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))

    def fit(self, df):
        d = df.dropna(subset=self.feats + ["f1"])
        x, g = d[self.feats].values, d.group_id.values
        y = (d.f1.values >= self.fail_f1).astype(int)
        self.medians = d[self.feats].median()
        self.n_fail = int((y == 0).sum())
        folds = list(GroupKFold(min(5, len(np.unique(g)))).split(x, y, g))
        n_ok = int((y == 1).sum())
        enough = min(self.n_fail, n_ok) >= config.MIN_FAILURE_EVENTS
        self.mode = "classifier" if enough else "f1-regression"
        oof = np.zeros(len(d))
        if self.mode == "classifier":
            for tr, te in folds:
                if len(np.unique(y[tr])) < 2:  # a fold without one class: constant prediction
                    oof[te] = y[tr].mean()
                else:
                    oof[te] = self._clf().fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
            self.model = self._clf().fit(x, y)
            self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, y)
            conf_oof = self.iso.predict(oof)
            coef = self.model[-1].coef_[0]
        else:
            t = _logit(d.f1.values)
            for tr, te in folds:
                oof[te] = self._reg().fit(x[tr], t[tr]).predict(x[te])
            self.model = self._reg().fit(x, t)
            self.residuals = np.sort(t - oof)
            conf_oof = self._prob_from_pred(oof)
            coef = self.model[-1].coef_
        self.coef = pd.Series(coef, index=self.feats).sort_values()
        self.oof = pd.DataFrame({"conf": conf_oof, "fail": 1 - y, "group_id": g,
                                 "method": d.method.values, "image_id": d.image_id.values})
        return self

    def _prob_from_pred(self, pred):
        thr = _logit(self.fail_f1)
        # P(pred + r >= thr) with r drawn from the out-of-fold residuals
        k = np.searchsorted(self.residuals, thr - np.asarray(pred), side="left")
        return 1.0 - k / len(self.residuals)

    def predict(self, df):
        x = df[self.feats].fillna(self.medians).values
        if self.mode == "classifier":
            raw = self.model.predict_proba(x)[:, 1]
            p = self.iso.predict(raw)
        else:
            raw = self.model.predict(x)
            p = self._prob_from_pred(raw)
        # tiny tie-break inside isotonic plateaus; does not change the order between plateaus
        return np.clip(p + 1e-6 * (raw - raw.min()) / (np.ptp(raw) + 1e-12), 0, 1)


def calibration_table(conf, y, bins=10):
    """Reliability-diagram table (with counts) and expected calibration error."""
    conf, y = np.asarray(conf, float), np.asarray(y, float)
    b = np.clip((conf * bins).astype(int), 0, bins - 1)
    df = pd.DataFrame({"bin": b, "conf": conf, "y": y})
    t = df.groupby("bin").agg(conf=("conf", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()
    ece = float(np.sum(t.n * np.abs(t.conf - t.observed)) / t.n.sum())
    return t, ece


def brier(conf, y):
    return float(np.mean((np.asarray(conf, float) - np.asarray(y, float)) ** 2))


# ---------- column confidence ----------
def likelihood_ratio(x, xy, a, sigma_noise):
    """Signed local likelihood statistic on the raw image: fixed-shape Gaussian + background
    versus background only, sqrt of the RSS reduction in noise units."""
    s = max(0.13 * a, 0.8)
    r = int(np.ceil(max(2.0, 0.45 * a)))
    h, w = x.shape
    out = np.zeros(len(xy))
    for i, (cx, cy) in enumerate(xy):
        c0, c1 = max(int(round(cx)) - r, 0), min(int(round(cx)) + r + 1, w)
        r0, r1 = max(int(round(cy)) - r, 0), min(int(round(cy)) + r + 1, h)
        yy, xx = np.mgrid[r0:r1, c0:c1]
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s)).ravel()
        v = x[r0:r1, c0:c1].ravel()
        design = np.column_stack([g, np.ones_like(g)])
        coef, *_ = np.linalg.lstsq(design, v, rcond=None)
        rss1 = np.sum((v - design @ coef) ** 2)
        rss0 = np.sum((v - v.mean()) ** 2)
        out[i] = np.sign(coef[0]) * np.sqrt(max(rss0 - rss1, 0) / max(sigma_noise ** 2, 1e-12))
    return out


def column_features(xy, score, x_raw, sigma_noise, a, others, raw_xy):
    """One row per detection. `others`: detection sets of other enhancers and perturbations."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    n = len(xy)
    if n == 0:
        return pd.DataFrame(columns=COL_FEATS)
    freq = np.zeros(n)
    pos = [[p] for p in xy]
    for o in others:
        o = np.asarray(o, float).reshape(-1, 2)
        if not len(o):
            continue
        d, j = cKDTree(o).query(xy)
        hit = d <= 1.0
        freq += hit
        for i in np.where(hit)[0]:
            pos[i].append(o[j[i]])
    spread = np.array([np.sqrt(np.mean(np.sum((np.array(p) - np.mean(p, 0)) ** 2, 1)))
                       if len(p) > 1 else 1.5 for p in pos])
    h, w = x_raw.shape
    border = np.minimum.reduce([xy[:, 0], xy[:, 1], w - 1 - xy[:, 0], h - 1 - xy[:, 1]])
    raw_xy = np.asarray(raw_xy, float).reshape(-1, 2)
    in_raw = ((cKDTree(raw_xy).query(xy)[0] <= 1.0).astype(float) if len(raw_xy)
              else np.zeros(n))
    return pd.DataFrame(dict(
        prom=score, prom_rel=np.asarray(score) / max(sigma_noise, 1e-6),
        freq=freq / max(len(others), 1), spread=spread, nn_ratio=nn_distances(xy) / a,
        lat_res=lattice_residual(xy, a) / a, border=border,
        lr_raw=likelihood_ratio(x_raw, xy, a, sigma_noise), in_raw=in_raw))


class ColumnConfidence:
    def fit(self, df):
        d = df.dropna(subset=["is_true"])
        x, y, g = d[COL_FEATS].values, d.is_true.astype(int).values, d.group_id.values

        def make():
            return HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.08,
                                                  random_state=0)

        oof = np.zeros(len(d))
        for tr, te in GroupKFold(min(5, len(np.unique(g)))).split(x, y, g):
            oof[te] = make().fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
        self.clf = make().fit(x, y)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, y)
        self.oof = pd.DataFrame({"p": self.iso.predict(oof), "y": y})
        # position-error bound: 90 % quantile model + split-conformal scale on held-out scenes
        tp = d[d.is_true == 1]
        scenes = np.unique(tp.group_id)
        rng = np.random.default_rng(config.SEED)
        cal = set(rng.choice(scenes, len(scenes) // 2, replace=False))
        fit_mask = ~tp.group_id.isin(cal).values
        q = config.COLUMN_COVERAGE
        self.q = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_depth=3, max_iter=200,
                                               random_state=0)
        self.q.fit(tp[COL_FEATS].values[fit_mask], tp.err.values[fit_mask])
        pred = np.maximum(self.q.predict(tp[COL_FEATS].values[~fit_mask]), 1e-3)
        ratio = tp.err.values[~fit_mask] / pred
        nc = len(ratio)
        self.scale = float(np.quantile(ratio, min(1.0, np.ceil((nc + 1) * q) / nc)))
        return self

    def predict(self, feats):
        x = feats[COL_FEATS].values
        p = np.clip(self.iso.predict(self.clf.predict_proba(x)[:, 1]), 0, 1)
        err = np.maximum(self.q.predict(x), 1e-3) * self.scale
        return p, err
