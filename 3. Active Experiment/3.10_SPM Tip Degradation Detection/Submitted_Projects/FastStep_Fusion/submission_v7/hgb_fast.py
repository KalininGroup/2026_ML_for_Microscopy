# -*- coding: utf-8 -*-
"""Fast NumPy inference for exported HistGradientBoosting models.

export_gbdt.predict_raw walks one tree at a time in Python (300 trees per
model -> ~100 ms per single-row call).  Streaming needs one prediction per
line, so we compile the exported trees into padded (n_trees, max_nodes)
arrays and traverse all trees simultaneously, one depth level at a time:
~0.2-0.4 ms per single-row prediction, bit-identical to export_gbdt.predict_raw
(same thresholds, same float32 arithmetic, same leaf accumulation order up to
float32 sum order).
"""
import numpy as np


class FastHGB:
    def __init__(self, ex):
        trees = ex["trees"]
        self.n_trees = len(trees)
        self.n_out = int(max(t["out"] for t in trees)) + 1
        M = int(max(len(t["feat"]) for t in trees))
        T = self.n_trees
        feat = np.zeros((T, M), np.int32)
        thr = np.zeros((T, M), np.float32)
        left = np.zeros((T, M), np.int32)
        right = np.zeros((T, M), np.int32)
        miss = np.zeros((T, M), np.int8)
        leaf = np.ones((T, M), dtype=bool)
        val = np.zeros((T, M), np.float32)
        out = np.zeros(T, np.int32)
        max_depth = 1
        for i, t in enumerate(trees):
            n = len(t["feat"])
            feat[i, :n] = t["feat"]; thr[i, :n] = t["thr"]
            left[i, :n] = t["left"]; right[i, :n] = t["right"]
            miss[i, :n] = t["miss"]; leaf[i, :n] = t["leaf"]; val[i, :n] = t["val"]
            out[i] = t["out"]
            # tree depth (root index 0, children indices > parent)
            depth = np.zeros(n, np.int32)
            for k in range(n):
                if leaf[i, k]:
                    continue
                d = depth[k] + 1
                li, ri = left[i, k], right[i, k]
                if li < n:
                    depth[li] = d
                if ri < n:
                    depth[ri] = d
            max_depth = max(max_depth, int(depth.max()) + 1)
        self.feat, self.thr, self.left, self.right = feat, thr, left, right
        self.miss, self.leaf, self.val, self.out = miss, leaf, val, out
        self.max_depth = max_depth
        self.tidx = np.arange(T, dtype=np.int32)
        self.baseline = np.asarray(ex["baseline"], dtype=np.float32).ravel()
        self.n_classes = int(ex.get("n_classes", 0))
        self.is_regressor = bool(ex.get("is_regressor", False))
        self.classes = np.asarray(ex.get("classes", np.array([], dtype=np.int64)))

    def _flatten(self):
        M = self.feat.shape[1]
        T = self.n_trees
        base = (np.arange(T, dtype=np.int32) * M)[:, None]
        self._M = M
        self._base = base
        self._ff = np.ascontiguousarray(self.feat.ravel())
        self._tf = np.ascontiguousarray(self.thr.ravel())
        self._lf = np.ascontiguousarray((left_flat := (base + self.left)).ravel())
        self._rf = np.ascontiguousarray((base + self.right).ravel())
        self._mf = np.ascontiguousarray(self.miss.ravel())
        self._leaf = np.ascontiguousarray(self.leaf.ravel())
        self._vf = np.ascontiguousarray(self.val.ravel())
        self._cur0 = base.ravel().copy()

    def predict_raw_row(self, row):
        """row: (d,) float; returns (n_out,) float32."""
        if not hasattr(self, "_ff"):
            self._flatten()
        cur = self._cur0.copy()
        ff, tf, lf, rf = self._ff, self._tf, self._lf, self._rf
        mf, leaff = self._mf, self._leaf
        for _ in range(self.max_depth):
            active = ~leaff[cur]
            if not active.any():
                break
            idxa = cur[active]
            x = row[ff[idxa]]
            go_left = (x <= tf[idxa]) | (np.isnan(x) & (mf[idxa] == 1))
            cur[active] = np.where(go_left, lf[idxa], rf[idxa])
        raw = self.baseline.copy()
        np.add.at(raw, self.out, self._vf[cur])
        return raw

    def predict_raw(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        n = X.shape[0]
        if n == 1:
            return self.predict_raw_row(X[0])[None, :]
        if n <= 8:
            out = np.empty((n, self.n_out), dtype=np.float32)
            for i in range(n):
                out[i] = self.predict_raw_row(X[i])
            return out
        return self._predict_raw_batch(X)

    def _predict_raw_batch(self, X):
        """Vectorised traversal over all rows at once: level-by-level gather (n, T)."""
        if not hasattr(self, "_ff"):
            self._flatten()
        n = X.shape[0]
        T = self.n_trees
        ff, tf, lf, rf = self._ff, self._tf, self._lf, self._rf
        mf, leaff = self._mf, self._leaf
        cur = np.broadcast_to(self._cur0, (n, T)).copy()
        for _ in range(self.max_depth):
            active = ~leaff[cur]
            idxa = np.flatnonzero(active)
            if idxa.size == 0:
                break
            rr = idxa // T
            flat = cur.ravel()[idxa]
            x = X[rr, ff[flat]]
            go_left = (x <= tf[flat]) | (np.isnan(x) & (mf[flat] == 1))
            nxt = np.where(go_left, lf[flat], rf[flat])
            curf = cur.ravel()
            curf[idxa] = nxt
            cur = curf.reshape(n, T)
        vals = self._vf[cur]
        raw = np.empty((n, self.n_out), dtype=np.float32)
        for k in range(self.n_out):
            mask = (self.out == k)
            raw[:, k] = vals[:, mask].sum(axis=1) + self.baseline[k]
        return raw

    def predict_proba(self, X):
        if self.is_regressor:
            raise ValueError("regressor; use predict()")
        raw = self.predict_raw(X)
        if self.n_classes == 2:
            z = raw[:, 0].astype(np.float64)
            p1 = 1.0 / (1.0 + np.exp(-z))
            return np.column_stack([1.0 - p1, p1])
        z = raw - raw.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        if not self.is_regressor:
            raise ValueError("classifier; use predict_proba()")
        return self.predict_raw(X)[:, 0].astype(np.float64)


def load_fast(path):
    import export_gbdt as eg
    return FastHGB(eg.load(path))
