# -*- coding: utf-8 -*-
"""Trigger-aligned 4-class classifier for submission_v7 (NumPy/SciPy-only inference).

Model + feature list live in classifier_meta.npz / classifier_hgb.npz beside this
file.  Supported kinds:
  * "hgb"    : multiclass HistGradientBoosting exported via export_gbdt (FastHGB)
  * "logreg" : L2 multinomial logistic regression on imputed/standardised features
  * "mlp"    : one-hidden-layer MLP (ReLU) on imputed/standardised features
All inference is NumPy/SciPy-only (no PyTorch, no scikit-learn, no joblib at inference time).
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
META_PATH = HERE / "classifier_meta.npz"
HGB_PATH = HERE / "classifier_hgb.npz"


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class _Classifier:
    def __init__(self):
        z = np.load(META_PATH, allow_pickle=False)
        self.kind = str(z["kind"])
        self.names = [str(s) for s in z["names"]]
        self.classes = np.asarray(z["classes"], dtype=np.int64) if "classes" in z.files else np.array([1, 2, 3, 4])
        self.w6 = float(z["ensemble_w_v6"]) if "ensemble_w_v6" in z.files else 0.0
        self.v6 = None
        if self.w6 > 0:
            import export_gbdt as eg
            import hgb_fast as hf
            ex6 = eg.load(str(HERE / "classifier_v6_synth.npz"))
            self.v6 = hf.FastHGB(ex6)
            self.v6_classes = np.asarray(ex6["classes"], dtype=np.int64)
        if self.kind == "hgb":
            import export_gbdt as eg
            import hgb_fast as hf
            ex = eg.load(str(HGB_PATH))
            self.hgb = hf.FastHGB(ex)
            self.hgb_classes = np.asarray(ex["classes"], dtype=np.int64)
        else:
            self.median = np.asarray(z["median"], dtype=np.float64)
            self.mean = np.asarray(z["mean"], dtype=np.float64)
            self.scale = np.asarray(z["scale"], dtype=np.float64)
            if self.kind == "logreg":
                self.W = np.asarray(z["W"], dtype=np.float64)
                self.b = np.asarray(z["b"], dtype=np.float64)
            elif self.kind == "mlp":
                self.W1 = np.asarray(z["W1"], dtype=np.float64)
                self.b1 = np.asarray(z["b1"], dtype=np.float64)
                self.W2 = np.asarray(z["W2"], dtype=np.float64)
                self.b2 = np.asarray(z["b2"], dtype=np.float64)
            else:
                raise ValueError(f"unknown classifier kind {self.kind!r}")

    def _prep(self, X):
        X = np.array(X, dtype=np.float64, copy=True)
        ind = ~np.isfinite(X)
        if ind.any():
            X[ind] = np.take(self.median, np.where(ind)[1])
        return (X - self.mean) / self.scale

    def predict_q(self, X, v6_features=None):
        """Return (n, 4) probabilities for classes 1..4 (optional v6 ensemble)."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if self.kind == "hgb":
            P = self.hgb.predict_proba(X)
            q = np.zeros((X.shape[0], 4), dtype=np.float64)
            for col, c in enumerate(self.hgb_classes):
                q[:, int(c) - 1] = P[:, col]
        elif self.kind == "logreg":
            q = _softmax(self._prep(X) @ self.W.T + self.b)
        else:
            Z = self._prep(X)
            H = np.maximum(Z @ self.W1.T + self.b1, 0.0)
            q = _softmax(H @ self.W2.T + self.b2)
        if self.w6 > 0 and v6_features is not None and self.v6 is not None:
            V = np.asarray(v6_features, dtype=np.float64)
            if V.ndim == 1:
                V = V[None, :]
            P6 = self.v6.predict_proba(V)
            q6 = np.zeros((V.shape[0], 4), dtype=np.float64)
            for col, c in enumerate(self.v6_classes):
                q6[:, int(c) - 1] = P6[:, col]
            q = (1.0 - self.w6) * q + self.w6 * q6
        return q


_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        _MODEL = _Classifier()
    return _MODEL


def _load_names():
    z = np.load(META_PATH, allow_pickle=False)
    return [str(s) for s in z["names"]]


FEATURE_NAMES = _load_names()


def predict_q(features):
    """(n,4) or (4,) class probabilities for classes 1..4, features in FEATURE_NAMES order."""
    return _model().predict_q(features)


def predict_class_probs(features, p_deg, v6_features=None):
    """5-class probabilities: probs[0] = 1 - p_deg, probs[1:] = p_deg * q."""
    p = float(np.clip(float(p_deg), 0.0, 1.0))
    X = np.asarray(features, dtype=np.float64).reshape(1, -1)
    v6 = None if v6_features is None else np.asarray(v6_features, dtype=np.float64).reshape(1, -1)
    q = _model().predict_q(X, v6_features=v6)[0]
    probs = np.zeros(5, dtype=np.float64)
    probs[0] = 1.0 - p
    probs[1:] = p * q
    probs = np.clip(probs, 0.0, None)
    s = float(probs.sum())
    if s > 0:
        probs /= s
    else:
        probs = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    return probs
