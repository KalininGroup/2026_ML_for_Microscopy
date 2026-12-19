import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from feat2 import load, fshift, cases, labels, beam_rule
from pairs import best_shift
from feats import polar_psd

def drift_nm(k, sigma_A=4.0, R=10):
    c, f, px = load(k); pa = float(c['pixel_A']); g = f / f.mean((1, 2), keepdims=True)
    rel = px - px[0]; sig = sigma_A / pa
    t = int(np.ceil(np.abs(rel).max())) + R + 3
    reg = [fshift(a, *r) for a, r in zip(g, rel)]
    ref = gaussian_filter(reg[0], sig)[t:-t, t:-t]
    s = [np.zeros(2)]
    for i in range(1, 5):
        s.append(best_shift(ref, gaussian_filter(reg[i], sig)[t:-t, t:-t], R))
    s = np.array(s) * pa / 10       # nm, specimen motion not in the log (sign irrelevant)
    tt = np.arange(5) * 2.0
    A = np.c_[np.ones(5), tt]
    coef, *_ = np.linalg.lstsq(A, s, rcond=None)
    dev = s - A @ coef
    return s, float(np.hypot(*coef[1])), float(np.abs(dev).max())    # shifts, rate nm/s, jump nm

def psd_steps(k):
    c, f, px = load(k); g = f / f.mean((1, 2), keepdims=True); rel = px - px[0]
    t = int(np.ceil(np.abs(rel).max())) + 3
    reg = [fshift(a, *r)[t:-t, t:-t] for a, r in zip(g, rel)]
    L, cnt = zip(*[polar_psd(a, nr=16, na=6) for a in reg]); L = np.array(L); w = np.maximum(cnt[0], 1)
    return np.array([np.mean((L[i + 1] - L[i]) ** 2 * w) / 2 for i in range(len(L) - 1)])

def defects(k):
    c, f, px = load(k); g = f / f.mean((1, 2), keepdims=True); rel = px - px[0]; N = float(c['counts_per_px'])
    reg = np.stack([fshift(a, *r) for a, r in zip(g, rel)]); med = np.median(reg, 0)
    res = np.stack([g[i] - fshift(med, *(-rel[i])) for i in range(len(g))])
    b = 4; m = res.mean(0)[b:-b, b:-b]
    col = m.mean(0); colz = np.abs(col - np.median(col)) / (1.4826 * np.median(np.abs(col - np.median(col))) + 1e-9)
    row = m.mean(1); rowz = np.abs(row - np.median(row)) / (1.4826 * np.median(np.abs(row - np.median(row))) + 1e-9)
    # isolated persistent pixels: positive in every frame, much larger than both the local neighbourhood and noise
    raw = np.stack([a / (median_filter(a, 3) + 1e-9) for a in g])[:, b:-b, b:-b]
    hot = int((raw.min(0) > 1.8).sum()); cold = int((raw.max(0) < 0.4).sum())
    move = float(np.abs(rel).max())
    return dict(colz=float(colz.max()), rowz=float(rowz.max()), hot=hot, cold=cold, move=move)
