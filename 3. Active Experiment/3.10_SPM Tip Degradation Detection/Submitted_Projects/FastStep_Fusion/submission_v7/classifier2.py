# -*- coding: utf-8 -*-
"""Classifier-v2 (Challenge 3.10): trigger-aligned 4-class classifier, NumPy/SciPy-only inference.

Model file: classifier2_model.npz beside this file (or out/classifier2_model.npz).
  * Stage 1: MLP 530 -> 64 -> 32 -> 4 (ReLU, softmax), inputs = 484 anchor-aligned
    features (classifier_features.extract at the FUSION2 anchor + expert h-block)
    + 46 classifier-v2 extras (module evidence, synthseq per-line class probs,
    trigger flags, v6 last-line class probs, v6-synthetic classifier probs).
    NaN -> train median; standardised with train mean/std.
  * Stage 2: ensemble with the frozen synthetic-trained v6 classifier
    (62/63 v6 anchor features; weight 0.15), embedded in the same npz.
  q = (1 - 0.15) * q_mlp + 0.15 * q_v6synth   (4 probs for classes 1..4)

Usage at the last line (anchor j from fusion2.anchor_of, p_last = p_deg[-1]):
    q = classifier2.predict_q(X, v6_features=X6)        # X (n,530), X6 (n,63)
    probs5 = classifier2.predict_class_probs(X, p_last, v6_features=X6)
FEATURE_NAMES / V6_FEATURE_NAMES give the required column order.
NumPy/SciPy-only; deterministic.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_MODEL_CANDIDATES = (HERE / "classifier2_model.npz",
                     HERE.parent / "out" / "classifier2_model.npz")


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class _Model:
    def __init__(self, path=None):
        p = Path(path) if path is not None else next(q for q in _MODEL_CANDIDATES if q.exists())
        z = np.load(p, allow_pickle=False)
        self.names = [str(s) for s in z["names"]]
        self.v6_names = [str(s) for s in z["v6_names"]]
        self.classes = np.asarray(z["classes"], dtype=np.int64)
        self.w6 = float(z["ensemble_w_v6"])
        self.median = np.asarray(z["median"], np.float64)
        self.mean = np.asarray(z["mean"], np.float64)
        self.scale = np.asarray(z["scale"], np.float64)
        self.W1 = np.asarray(z["W1"], np.float64); self.b1 = np.asarray(z["b1"], np.float64)
        self.W2 = np.asarray(z["W2"], np.float64); self.b2 = np.asarray(z["b2"], np.float64)
        self.W3 = np.asarray(z["W3"], np.float64); self.b3 = np.asarray(z["b3"], np.float64)
        # embedded v6 synthetic HGB (padded trees)
        self.v6_T = int(z["v6_T"][0]); self.v6_M = int(z["v6_M"][0])
        self.v6_n_out = int(z["v6_n_out"][0]); self.v6_max_depth = int(z["v6_max_depth"][0])
        self.v6_feat = np.asarray(z["v6_feat"], np.int32); self.v6_thr = np.asarray(z["v6_thr"], np.float32)
        self.v6_left = np.asarray(z["v6_left"], np.int32); self.v6_right = np.asarray(z["v6_right"], np.int32)
        self.v6_miss = np.asarray(z["v6_miss"], np.int8); self.v6_leaf = np.asarray(z["v6_leaf"], bool)
        self.v6_val = np.asarray(z["v6_val"], np.float32); self.v6_out = np.asarray(z["v6_out"], np.int32)
        self.v6_baseline = np.asarray(z["v6_baseline"], np.float32).ravel()
        self.v6_classes = np.asarray(z["v6_classes"], np.int64)
        self._build_hgb_flat()

    def _build_hgb_flat(self):
        T, M = self.v6_T, self.v6_M
        base = (np.arange(T, dtype=np.int32) * M)[:, None]
        self._h_base = base.ravel().copy()
        self._h_feat = np.ascontiguousarray(self.v6_feat.ravel())
        self._h_thr = np.ascontiguousarray(self.v6_thr.ravel())
        self._h_left = np.ascontiguousarray((base + self.v6_left).ravel())
        self._h_right = np.ascontiguousarray((base + self.v6_right).ravel())
        self._h_miss = np.ascontiguousarray(self.v6_miss.ravel())
        self._h_leaf = np.ascontiguousarray(self.v6_leaf.ravel())
        self._h_val = np.ascontiguousarray(self.v6_val.ravel())

    def _hgb_raw(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        n = X.shape[0]; T = self.v6_T
        cur = np.broadcast_to(self._h_base, (n, T)).copy()
        for _ in range(self.v6_max_depth):
            active = ~self._h_leaf[cur]
            idxa = np.flatnonzero(active)
            if idxa.size == 0:
                break
            rr = idxa // T
            flat = cur.ravel()[idxa]
            x = X[rr, self._h_feat[flat]]
            go_left = (x <= self._h_thr[flat]) | (np.isnan(x) & (self._h_miss[flat] == 1))
            cur.ravel()[idxa] = np.where(go_left, self._h_left[flat], self._h_right[flat])
        vals = self._h_val[cur]
        raw = np.empty((n, self.v6_n_out), dtype=np.float32)
        for k in range(self.v6_n_out):
            raw[:, k] = vals[:, self.v6_out == k].sum(axis=1) + self.v6_baseline[k]
        return raw

    def _v6_proba(self, X6):
        raw = self._hgb_raw(X6)
        z = raw - raw.max(axis=1, keepdims=True)
        e = np.exp(z.astype(np.float64))
        q = e / e.sum(axis=1, keepdims=True)
        # reorder columns to classes 1..4 if needed
        out = np.zeros_like(q)
        for j, c in enumerate(self.v6_classes):
            out[:, int(c) - 1] = q[:, j]
        return out

    def _mlp_q(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        X = np.where(np.isfinite(X), X, self.median[None, :])
        Z = (X - self.mean) / self.scale
        H1 = np.maximum(Z @ self.W1 + self.b1, 0.0)
        H2 = np.maximum(H1 @ self.W2 + self.b2, 0.0)
        q = _softmax(H2 @ self.W3 + self.b3)
        out = np.zeros((q.shape[0], 4), dtype=np.float64)
        for j, c in enumerate(self.classes):
            out[:, int(c) - 1] = q[:, j]
        return out

    def predict_q(self, X, v6_features=None):
        q = self._mlp_q(X)
        if self.w6 > 0 and v6_features is not None:
            q = (1.0 - self.w6) * q + self.w6 * self._v6_proba(v6_features)
        return q


_MODEL = None
FEATURE_NAMES = None
V6_FEATURE_NAMES = None


def _get():
    global _MODEL, FEATURE_NAMES, V6_FEATURE_NAMES
    if _MODEL is None:
        _MODEL = _Model()
        FEATURE_NAMES = _MODEL.names
        V6_FEATURE_NAMES = _MODEL.v6_names
    return _MODEL


def predict_q(features, v6_features=None):
    """(n,4) or (4,) class probabilities for classes 1..4."""
    q = _get().predict_q(features, v6_features=v6_features)
    return q[0] if np.asarray(features).ndim == 1 else q


def predict_class_probs(features, p_last, v6_features=None):
    """5-class probabilities in detector protocol: [1-p, p*q1..p*q4] normalised."""
    m = _get()
    p = float(np.clip(float(p_last), 0.0, 1.0))
    X = np.asarray(features, dtype=np.float64).reshape(1, -1)
    v6 = None if v6_features is None else np.asarray(v6_features, dtype=np.float64).reshape(1, -1)
    q = m.predict_q(X, v6_features=v6)[0]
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


if __name__ == "__main__":
    m = _get()
    print("features:", len(m.names), "v6 features:", len(m.v6_names), "w6:", m.w6)
