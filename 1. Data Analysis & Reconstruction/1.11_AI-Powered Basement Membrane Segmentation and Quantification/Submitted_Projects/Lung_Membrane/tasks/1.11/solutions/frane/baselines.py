"""Simple baselines: mark everything, dark-pixel threshold, ridge filter, random forest on classical filters (ilastik-style)."""
import time, numpy as np, cv2
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from common import *
def feats(a):
    F = [a]
    for s in (1, 2, 4, 8, 16, 32):
        g = ndi.gaussian_filter(a, s); gx, gy = ndi.sobel(g, 1), ndi.sobel(g, 0)
        xx, yy, xy = ndi.gaussian_filter(a, s, (0, 2)), ndi.gaussian_filter(a, s, (2, 0)), ndi.gaussian_filter(a, s, (1, 1))
        r = np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2); m = (xx + yy) / 2
        F += [g, np.hypot(gx, gy), (m + r) * s * s, (m - r) * s * s, np.sqrt(np.maximum(ndi.gaussian_filter(a * a, s) - g * g, 0))]
    return np.stack(F, -1).astype(np.float32)
W = {i: work_pair(i) for i in IDS}; X = {i: feats(W[i][0]) for i in IDS}
evaluate("b_all", {i: np.ones(W[i][0].shape) for i in IDS}, 0)
evaluate("b_dark", {i: 1 - np.clip(ndi.gaussian_filter(W[i][0], 1.5), 0, 1) for i in IDS})
def ridge(i, sign):
    r = np.max([sign * X[i][..., 1 + 5 * k + (2 if sign > 0 else 3)] for k in (1, 2, 3)], 0); r = np.maximum(r, 0); return np.clip(r / np.percentile(r, 99.5), 0, 1)
evaluate("b_ridge_dark", {i: ridge(i, 1) for i in IDS}); evaluate("b_ridge_bright", {i: ridge(i, -1) for i in IDS})
t = time.time(); rng = np.random.default_rng(0); P = {}
for f in FOLDS:
    xs, ys = [], []
    for i in IDS:
        if i in f: continue
        m = W[i][1].ravel(); x = X[i].reshape(-1, X[i].shape[-1])
        for c, n in ((1, 8000), (0, 24000)):
            j = rng.choice(np.flatnonzero(m == c), min(n, (m == c).sum()), replace=False); xs.append(x[j]); ys.append(np.full(len(j), c))
    rf = RandomForestClassifier(200, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(np.concatenate(xs), np.concatenate(ys))
    for i in f: P[i] = ndi.gaussian_filter(rf.predict_proba(X[i].reshape(-1, X[i].shape[-1]))[:, 1].reshape(W[i][0].shape), 1)
evaluate("b_rf", P); print("rf s", round(time.time() - t))
