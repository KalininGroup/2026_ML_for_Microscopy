# -*- coding: utf-8 -*-
"""NumPy MLP inference + npz export for synthseq (3.10).

No PyTorch, scikit-learn or joblib imports here; usable by the NumPy/SciPy-only detector.
"""
import numpy as np

CLIP_RAW = 80.0
CLIP_STD = 8.0
MIN_ONSET = 103


def prep_mlp(X, mean, std, clip_raw=CLIP_RAW, clip_std=CLIP_STD, batch=16384):
    """(N,F) float32 -> standardized/clipped (N,F) float32."""
    X = np.asarray(X, np.float32)
    n = X.shape[0]
    out = np.empty_like(X)
    for s in range(0, n, batch):
        xb = np.clip(X[s:s + batch], -clip_raw, clip_raw)
        out[s:s + batch] = np.clip((xb - mean) / std, -clip_std, clip_std)
    return out


def predict_probs(X, exp, batch=16384):
    """Forward pass: exp dict with layers [(W (in,out), b)], mean, std. Returns (N,5) softmax."""
    X = np.asarray(X, np.float32)
    n = X.shape[0]
    mean = exp["mean"]; std = exp["std"]
    layers = exp["layers"]
    out = np.empty((n, 5), np.float32)
    for s in range(0, n, batch):
        xb = X[s:s + batch]
        h = prep_mlp(xb, mean, std, exp.get("clip_raw", CLIP_RAW), exp.get("clip_std", CLIP_STD),
                     batch=len(xb))
        for li, (W, b) in enumerate(layers):
            h = h @ W + b
            if li < len(layers) - 1:
                h = np.maximum(h, 0.0)
        h = h - h.max(axis=1, keepdims=True)
        e = np.exp(h)
        out[s:s + batch] = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    return out


def predict_scan(Xfull, exp, n_lines=1024):
    """Xfull (T<=n_lines, F) rows starting at detector line 0 -> (p_deg (n_lines,), cls_last (5,))."""
    T = Xfull.shape[0]
    probs = predict_probs(Xfull, exp)
    p = np.zeros(n_lines, np.float32)
    p[:T] = 1.0 - probs[:, 0]
    p[:MIN_ONSET] = 0.0
    cls_last = probs[-1].astype(np.float32)
    return p, cls_last


def save_npz(path, layers, mean, std, extra=None, clip_raw=CLIP_RAW, clip_std=CLIP_STD):
    arr = dict(mean=np.asarray(mean, np.float32), std=np.asarray(std, np.float32),
               clip_raw=np.array([clip_raw], np.float32), clip_std=np.array([clip_std], np.float32),
               n_layers=np.array([len(layers)], np.int32))
    for i, (W, b) in enumerate(layers):
        arr[f"W{i}"] = np.asarray(W, np.float32)
        arr[f"b{i}"] = np.asarray(b, np.float32)
    if extra:
        for k, v in extra.items():
            arr[k] = np.asarray(v)
    np.savez_compressed(path, **arr)


def load_npz(path):
    z = np.load(path)
    n = int(z["n_layers"][0])
    exp = dict(layers=[(z[f"W{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)) for i in range(n)],
               mean=z["mean"].astype(np.float32), std=z["std"].astype(np.float32),
               clip_raw=float(z["clip_raw"][0]), clip_std=float(z["clip_std"][0]))
    return exp, z
