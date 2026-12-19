"""Shared loading, patch localisation and feature code for Challenge 1.3.

The organisers' pickles are loaded exactly as supplied (PI decision); every
script that touches them is run with `python -I`.
"""
import os, pickle
import numpy as np

TRACES = ['gpt_decision_trace_0', 'gpt_decision_trace_1', 'gpt_decision_trace_2',
          'simulated_decision_trace_0', 'simulated_decision_trace_1',
          'simulated_decision_trace_2', 'simulated_decision_trace_3',
          'simulated_decision_trace_4', 'simulated_decision_trace_5',
          'simulated_decision_trace_6']

FEATURES = ['mean', 'std', 'p90_p10', 'grad_energy', 'lap_var', 'entropy',
            'low_amp_frac', 'anisotropy', 'center_surround', 'skew',
            'slot_index', 'slot_center', 'dist_prev', 'dist_min_hist', 'dist_center']

PATCH_FEATURES = FEATURES[:10]


def load_image(data_dir):
    """Normalised Amplitude2Retrace channel the patches were cut from."""
    from igor2 import binarywave
    w = binarywave.load(os.path.join(data_dir, 'scan_main_0000.ibw'))['wave']
    ch = w['wData'][:, :, 2].astype(np.float64)
    nrm = (ch - ch.min()) / (ch.max() - ch.min())
    return nrm


def load_trace(data_dir, name):
    with open(os.path.join(data_dir, name + '.pkl'), 'rb') as f:
        d = pickle.load(f)
    return [d[k] for k in sorted(d.keys())]


def build_index(img, k=20):
    """Index every 20x20 window by its mean, for tolerance matching.

    The patches are float32 copies of the normalised channel, so exact
    equality fails in the last bits; we match on the window mean and then
    verify the whole window to 1e-5.
    """
    H, W = img.shape
    cs = np.zeros((H + 1, W + 1))
    cs[1:, 1:] = img.cumsum(0).cumsum(1)
    s = (cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]) / (k * k)
    means = s.ravel()
    order = np.argsort(means)
    return {'means': means[order], 'order': order, 'nw': s.shape, 'k': k}


def locate(patch, img, idx, k=20, tol=1e-5):
    """Return (row, col) centre of the patch in img, or None."""
    m = float(np.asarray(patch, np.float64).mean())
    mm, order, (nr, nc) = idx['means'], idx['order'], idx['nw']
    lo = np.searchsorted(mm, m - tol); hi = np.searchsorted(mm, m + tol)
    for t in order[lo:hi]:
        i, j = int(t) // nc, int(t) % nc
        if np.abs(img[i:i + k, j:j + k].T - patch).max() < tol:
            return (i + k // 2, j + k // 2)
    return None


def patch_features(p):
    """Ten features computed from the 20x20 patch alone."""
    p = p.astype(np.float64)
    gy, gx = np.gradient(p)
    grad = np.hypot(gx, gy)
    lap = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * p[1:-1, 1:-1])
    h, _ = np.histogram(p, bins=16, range=(0.0, 1.0))
    q = h / h.sum()
    ent = -np.sum(q[q > 0] * np.log(q[q > 0]))
    ex = np.mean(gx ** 2); ey = np.mean(gy ** 2)
    aniso = abs(ex - ey) / (ex + ey + 1e-12)
    cen = p[6:14, 6:14].mean()
    mask = np.ones_like(p, bool); mask[6:14, 6:14] = False
    sur = p[mask].mean()
    sd = p.std()
    skew = np.mean((p - p.mean()) ** 3) / (sd ** 3 + 1e-12)
    return [p.mean(), sd, np.percentile(p, 90) - np.percentile(p, 10),
            grad.mean(), lap.var(), ent, float(np.mean(p < 0.3)), aniso,
            cen - sur, skew]


def build_table(data_dir, name, img=None, idx=None):
    """Return dict with X (n_steps, 20, n_feat), y (n_steps,), pos (n_steps,20,2)."""
    if img is None:
        img = load_image(data_dir)
    if idx is None:
        idx = build_index(img)
    steps = load_trace(data_dir, name)
    n = len(steps)
    X = np.zeros((n, 20, len(FEATURES)))
    y = np.zeros(n, int)
    pos = np.full((n, 20, 2), -1, int)
    hist = []           # centres of the picks made BEFORE the current step
    for t, s in enumerate(steps):
        y[t] = int(s['selected_candidate'])
        pf = []
        for c, patch in enumerate(s['patches']):
            patch = np.asarray(patch)
            pf.append(patch_features(patch))
            loc = locate(patch, img, idx)
            if loc is not None:
                pos[t, c] = loc
        pf = np.asarray(pf)
        X[t, :, :10] = pf
        X[t, :, 10] = np.arange(20)
        X[t, :, 11] = np.abs(np.arange(20) - 9.5)
        pc = pos[t].astype(float)
        prev = np.asarray(hist[-1], float) if hist else np.array([128.0, 128.0])
        X[t, :, 12] = np.hypot(pc[:, 0] - prev[0], pc[:, 1] - prev[1])
        if hist:
            H = np.asarray(hist, float)
            d = np.hypot(pc[:, None, 0] - H[None, :, 0], pc[:, None, 1] - H[None, :, 1])
            X[t, :, 13] = d.min(axis=1)
        else:
            X[t, :, 13] = X[t, :, 12]
        X[t, :, 14] = np.hypot(pc[:, 0] - 127.5, pc[:, 1] - 127.5)
        hist.append(tuple(pos[t, y[t]]) if pos[t, y[t], 0] >= 0 else tuple(s['position']))
    return dict(X=X, y=y, pos=pos)


# Label-free pruning: of each pair of features with |r| > 0.85 over all 20,000
# candidate patches we keep one (low_amp_frac, p90_p10, lap_var dropped).
# Decided from the feature-feature correlation matrix only, never from choices.
DROP = ['p90_p10', 'low_amp_frac', 'lap_var']
USE = [i for i, f in enumerate(FEATURES) if f not in DROP]
USED_FEATURES = [FEATURES[i] for i in USE]


def sel(X):
    return X[..., USE]
