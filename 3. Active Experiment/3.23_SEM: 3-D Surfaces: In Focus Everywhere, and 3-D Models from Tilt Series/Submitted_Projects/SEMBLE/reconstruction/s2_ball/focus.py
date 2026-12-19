"""Frozen S2-a focus pipeline (Petar): DoG focus energy, log-parabola peak, edge-aware smoothing. No truth anywhere.
Functions copied from console_work/g_code/g_lib.py (energy, peak, smooth_edge, focus, sphere_caps)."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter, uniform_filter

CFG = dict(sigma=1.0, window=21, lam=30.0, sig_i=50.0, cpow=1.0, ds=4)
SPH = dict(q=0.33, s=1.0, sub_pct=15, rmin_px=20, open_r=5, feather=3.0)


def energy(F, sigma, window):
    one = lambda f: uniform_filter((gaussian_filter(f.astype(np.float32), sigma) - gaussian_filter(f.astype(np.float32), 2 * sigma)) ** 2, window)
    with ThreadPoolExecutor(4) as pool:          # one frame per thread (scipy releases the GIL); compute time is billed
        return np.array(list(pool.map(one, F)))


def peak(E, H):
    N = len(H); k = E.argmax(0); ii, jj = np.indices(k.shape)
    kc = np.clip(k, 1, N - 2)
    a, b, c = (np.log(E[kc + d, ii, jj] + 1e-6) for d in (-1, 0, 1)); den = a - 2 * b + c
    ok = den < -1e-9; off = np.where(ok, 0.5 * (a - c) / np.where(ok, den, 1), 0.0)
    return H[kc] + np.clip(off, -1, 1) * (H[1] - H[0]), k


def smooth_edge(h, conf, guide, lam=20.0, sig_i=12.0, ds=4, cpow=2.0, cclip=4.0):
    import scipy.sparse as sp, scipy.sparse.linalg as spl, cv2
    Hh, W = h.shape; hh, ww = Hh // ds, W // ds
    dn = lambda a: cv2.resize(a.astype(np.float32), (ww, hh), interpolation=cv2.INTER_AREA).astype(np.float64)
    h_, c_, g_ = dn(h), dn(conf), dn(guide)
    c_ = np.clip(c_ / (np.median(c_) + 1e-9), 0, cclip) ** cpow + 1e-3
    n = hh * ww; idx = np.arange(n).reshape(hh, ww); r, cl, v = [], [], []
    for dy, dx in ((0, 1), (1, 0)):
        a = idx[: hh - dy, : ww - dx].ravel(); b = idx[dy:, dx:].ravel()
        d = (g_[: hh - dy, : ww - dx] - g_[dy:, dx:]).ravel(); w = lam * np.exp(-(d / sig_i) ** 2)
        r += [a, b, a, b]; cl += [a, b, b, a]; v += [w, w, -w, -w]
    L = sp.coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(cl))), shape=(n, n)).tocsr()
    x = spl.spsolve((L + sp.diags(c_.ravel())).tocsc(), (c_ * h_).ravel()).reshape(hh, ww)
    return cv2.resize(x.astype(np.float32), (W, Hh), interpolation=cv2.INTER_LINEAR)


def sphere_caps(hs, conf, px_um, q=0.25, open_r=5, s=1.0, sub_pct=5, rmin_px=20, max_balls=600, feather=3.0):
    lowc = conf <= np.quantile(conf, q); lowc = ndi.binary_opening(lowc, structure=np.ones((2 * open_r + 1,) * 2))
    sub = np.percentile(hs, sub_pct); out = hs.copy(); W = np.zeros(hs.shape, np.float32); dt = ndi.distance_transform_edt(lowc); mask = lowc.copy(); info = []
    for _ in range(max_balls):
        i = np.argmax(dt); r_px = dt.flat[i]
        if r_px < rmin_px: break
        cy, cx = np.unravel_index(i, dt.shape); R_px = r_px * s; pad = int(R_px * 2 + 6)
        y0, y1, x0, x1 = max(cy - pad, 0), min(cy + pad + 1, hs.shape[0]), max(cx - pad, 0), min(cx + pad + 1, hs.shape[1])
        yy, xx = np.mgrid[y0:y1, x0:x1]; d = np.hypot(yy - cy, xx - cx); disc = (d <= r_px) & mask[y0:y1, x0:x1]
        Ru = R_px * px_um; z = sub + Ru + np.sqrt(np.maximum(Ru ** 2 - (d * px_um) ** 2, 0.0))
        out[y0:y1, x0:x1][disc] = z[disc]; W[y0:y1, x0:x1][disc] = 1.0; info.append((cy, cx, r_px, sub + 2 * Ru))
        mask[y0:y1, x0:x1][d <= r_px] = False; dt[y0:y1, x0:x1] = ndi.distance_transform_edt(mask[y0:y1, x0:x1]) if mask[y0:y1, x0:x1].any() else 0
    if feather > 0: Wf = np.clip(ndi.gaussian_filter(W, feather) * 1.5, 0, 1); out = np.where(W > 0, out, hs * (1 - Wf) + out * Wf)
    return out, info


def focus(d, E=None, idx=None):
    """Frozen focus pipeline on a stack dict (or a given energy volume): returns raw h, smoothed hs, conf, guide."""
    E = energy(d["F"], CFG["sigma"], CFG["window"]) if E is None else E
    idx = np.arange(len(d["H"])) if idx is None else idx
    E, H, F = E[idx], d["H"][idx], d["F"][idx]
    h, k = peak(E, H); conf = E.max(0) / (np.percentile(E, 10, axis=0) + 1e-6)
    guide = gaussian_filter(np.take_along_axis(F, k[None], 0)[0].astype(np.float32), 1.5)
    hs = smooth_edge(h, conf, guide, lam=CFG["lam"], sig_i=CFG["sig_i"], cpow=CFG["cpow"], ds=CFG["ds"])
    return h, hs, conf, guide
