# -*- coding: utf-8 -*-
"""NumPy/SciPy-only float64 inference for the earlier v6 build's frozen 4-class HistGBDT
classifier (cls_synth_v3_model.joblib, exported to v6_cls_model.npz).

Used only to reproduce the v6 detector's last-line class_probs[1:5] as 4 of the
530 inputs of classifier2 (x_v6_last_q_1..4).  float64 thresholds/values are kept
so predictions are bit-identical to sklearn's predict_proba.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "v6_cls_model.npz"


class V6Cls:
    def __init__(self, path=None):
        z = np.load(Path(path) if path is not None else MODEL_PATH, allow_pickle=False)
        self.feat = z["feat"]; self.thr = z["thr"]; self.left = z["left"]; self.right = z["right"]
        self.miss = z["miss"]; self.leaf = z["leaf"]; self.val = z["val"]; self.out = z["out"]
        self.baseline = np.asarray(z["baseline"], np.float64)
        self.classes = np.asarray(z["classes"], np.int64)
        self.n_trees = int(self.feat.shape[0])
        self.n_out = int(self.baseline.size)
        M = int(self.feat.shape[1])
        base = (np.arange(self.n_trees, dtype=np.int32) * M)[:, None]
        self._cur0 = base.ravel().copy()
        self._ff = np.ascontiguousarray(self.feat.ravel())
        self._tf = np.ascontiguousarray(self.thr.ravel())
        self._lf = np.ascontiguousarray((base + self.left).ravel())
        self._rf = np.ascontiguousarray((base + self.right).ravel())
        self._mf = np.ascontiguousarray(self.miss.ravel())
        self._leaff = np.ascontiguousarray(self.leaf.ravel())
        self._vf = np.ascontiguousarray(self.val.ravel())
        T = self.n_trees
        self._T = T

    def predict_proba(self, X):
        """X (63,) or (n,63) float64 -> (n,4) probabilities for self.classes (1..4)."""
        X = np.asarray(X, np.float64)
        if X.ndim == 1:
            X = X[None, :]
        n = X.shape[0]
        T = self._T
        cur = np.broadcast_to(self._cur0, (n, T)).copy()
        ff, tf, lf, rf = self._ff, self._tf, self._lf, self._rf
        mf, leaff = self._mf, self._leaff
        while True:
            active = ~leaff[cur]
            idxa = np.flatnonzero(active)
            if idxa.size == 0:
                break
            rr = idxa // T
            flat = cur.ravel()[idxa]
            x = X[rr, ff[flat]]
            gl = (x <= tf[flat]) | (np.isnan(x) & (mf[flat] == 1))
            curf = cur.ravel()
            curf[idxa] = np.where(gl, lf[flat], rf[flat])
            cur = curf.reshape(n, T)
        vals = self._vf[cur]
        raw = np.empty((n, self.n_out), np.float64)
        for k in range(self.n_out):
            raw[:, k] = vals[:, self.out == k].sum(axis=1) + self.baseline[k]
        z = raw - raw.max(axis=1, keepdims=True)
        e = np.exp(z)
        q = e / e.sum(axis=1, keepdims=True)
        out = np.zeros_like(q)
        for j, c in enumerate(self.classes):
            out[:, int(c) - 1] = q[:, j]
        return out


_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        _MODEL = V6Cls()
    return _MODEL
