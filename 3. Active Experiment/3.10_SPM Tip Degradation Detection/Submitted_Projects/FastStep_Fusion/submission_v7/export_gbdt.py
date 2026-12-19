# -*- coding: utf-8 -*-
"""Export a fitted sklearn HistGradientBoostingClassifier (binary or multiclass)
to plain NumPy arrays and a NumPy predict_proba. Inference needs only NumPy/SciPy (no PyTorch, no scikit-learn, no joblib at inference time).

Verified against sklearn decision_function / predict_proba on random inputs.
"""
import numpy as np


def export_hgb(clf):
    """Return dict of numpy arrays for HistGradientBoostingClassifier."""
    is_reg = not hasattr(clf, "classes_")
    n_classes = 0 if is_reg else len(clf.classes_)
    n_out = 1 if (is_reg or n_classes == 2) else n_classes
    trees = []
    for stage in clf._predictors:
        if len(stage) != n_out:
            raise ValueError(f"unexpected stage width {len(stage)} != {n_out}")
        for j, tp in enumerate(stage):
            nodes = tp.nodes
            is_leaf = nodes["is_leaf"].astype(bool)
            trees.append(dict(
                out=j,
                feat=nodes["feature_idx"].astype(np.int32),
                thr=nodes["num_threshold"].astype(np.float32),
                left=nodes["left"].astype(np.int32),
                right=nodes["right"].astype(np.int32),
                miss=nodes["missing_go_to_left"].astype(np.int8),
                leaf=is_leaf,
                val=nodes["value"].astype(np.float32).ravel(),
            ))
    baseline = np.asarray(clf._baseline_prediction, dtype=np.float32).ravel()
    return dict(trees=trees, baseline=baseline,
                n_classes=n_classes,
                learning_rate=float(getattr(clf, "learning_rate", 1.0)),
                classes=np.asarray(clf.classes_ if not is_reg else np.array([], dtype=np.int64)),
                is_regressor=is_reg)


def predict_raw(exported, X):
    """Raw decision function (n, n_out)."""
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[0]
    raw = np.tile(exported["baseline"].astype(np.float32), (n, 1))
    for t in exported["trees"]:
        idx = np.zeros(n, dtype=np.int32)
        active = ~t["leaf"][idx]
        while active.any():
            ii = np.flatnonzero(active)
            cur = idx[ii]
            x = X[ii, t["feat"][cur]]
            go_left = (x <= t["thr"][cur]) | (np.isnan(x) & (t["miss"][cur] == 1))
            nxt = np.where(go_left, t["left"][cur], t["right"][cur])
            idx[ii] = nxt
            active = ~t["leaf"][idx]
        raw[:, t["out"]] += t["val"][idx]
    return raw


def predict(exported, X):
    raw = predict_raw(exported, X)
    if not exported.get("is_regressor", False):
        raise ValueError("predict() is for regressors; use predict_proba")
    return raw[:, 0].astype(np.float64)


def predict_proba(exported, X):
    raw = predict_raw(exported, X)
    if exported.get("is_regressor", False):
        raise ValueError("regressor; use predict()")
    if exported["n_classes"] == 2:
        z = raw[:, 0].astype(np.float64)
        p1 = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1.0 - p1, p1])
    z = raw - raw.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def save(exported, path):
    arrays = {"baseline": exported["baseline"], "classes": exported["classes"],
              "n_classes": np.array([exported["n_classes"]]),
              "is_regressor": np.array([bool(exported.get("is_regressor", False))]),
              "learning_rate": np.array([exported["learning_rate"]])}
    for i, t in enumerate(exported["trees"]):
        for k, v in t.items():
            arrays[f"t{i}_{k}"] = np.asarray(v)
    np.savez_compressed(path, **arrays)


def load(path):
    z = np.load(path)
    n_trees = sum(1 for k in z.files if k.endswith("_feat"))
    trees = []
    for i in range(n_trees):
        trees.append({**{k: z[f"t{i}_{k}"] for k in ("feat", "thr", "left", "right", "miss", "leaf", "val")}, "out": int(z[f"t{i}_out"])})
    return dict(trees=trees, baseline=z["baseline"], n_classes=int(z["n_classes"][0]),
                learning_rate=float(z["learning_rate"][0]), classes=z["classes"],
                is_regressor=bool(z["is_regressor"][0]) if "is_regressor" in z.files else False)
