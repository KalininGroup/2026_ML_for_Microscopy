"""Find atoms in an atomic-resolution STEM image of graphene with heavier dopants, without training.

1. Lattice period from the FFT (graphene {100} spots, d100 = 1.5 a_CC).
2. Bragg filter: keep the strongest spots on the first three lattice rings (+ low frequencies).
   This removes most shot noise but keeps every lattice site, so it works on single noisy frames.
3. Atom candidates = local maxima of the Bragg-filtered image.
4. Lattice mask: keep regions where the Bragg image explains the local contrast
   (removes holes, vacuum and amorphous contamination).
5. Refine each position by intensity-weighted centre of mass on the lightly smoothed raw image.
6. Dopants: atom-sized spots much brighter than typical spots (difference of Gaussians),
   outside bright contamination.
Output rows [row, col, class], class 0 = C, 1 = dopant (same format as the 2.2 challenge coordinates).
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def lattice_cc_px(img, pad=4):
    """C-C distance in pixels from graphene's {100} FFT spots (d100 = 1.5 a_CC).
    The FFT is zero-padded so the spot radius is resolved finely even in small fields of view."""
    im = img - ndi.gaussian_filter(img, 20)
    win = np.outer(np.hanning(im.shape[0]), np.hanning(im.shape[1]))
    N = pad * max(im.shape); F = np.abs(np.fft.fftshift(np.fft.fft2(im * win, s=(N, N)))) ** 2
    y, x = np.indices(F.shape); r = np.hypot(y - N // 2, x - N // 2)
    n = N // 2; rb = np.round(r).astype(int)
    prof = (np.bincount(rb.ravel(), F.ravel()) / np.maximum(np.bincount(rb.ravel()), 1))[:n] * (np.arange(n) + 1.0)
    lo, hi = max(4 * pad, n // 60), n // 3
    kpk = lo + np.argmax(ndi.gaussian_filter1d(prof[lo:hi], pad))
    a_, b_, c_ = prof[kpk - 1], prof[kpk], prof[kpk + 1]; kpk = kpk + 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_ + 1e-12)
    return N / kpk / 1.5


def bragg_filter(img, a, width=3.0):
    H, W = img.shape
    F = np.fft.fftshift(np.fft.fft2(img - img.mean())); P = ndi.gaussian_filter(np.abs(F) ** 2, 1)
    y, x = np.indices(P.shape); r = np.hypot(y - H // 2, x - W // 2)
    k1 = H / (1.5 * a); mask = np.exp(-r ** 2 / (2 * width ** 2))
    for kr in (k1, k1 * np.sqrt(3), 2 * k1):
        Pm = np.where(np.abs(r - kr) < 0.12 * kr, P, 0)
        pk = np.argwhere((Pm == ndi.maximum_filter(Pm, size=max(3, int(0.4 * kr)))) & (Pm > 0))
        if not len(pk): continue
        v = Pm[tuple(pk.T)]; o = np.argsort(-v); pk = pk[o[:12]][v[o[:12]] > 0.25 * v[o[0]]]   # split spots (drift, two domains) kept
        for py, px in pk: mask += np.exp(-((y - py) ** 2 + (x - px) ** 2) / (2 * width ** 2))
    return np.real(np.fft.ifft2(np.fft.ifftshift(F * np.clip(mask, 0, 1))))


def local_bragg(img, a, tile=128):
    """Bragg filter in overlapping tiles (handles lattice distortion that varies across the field)."""
    H, W = img.shape; tile = min(tile, H, W); step = tile // 2
    w1 = np.hanning(tile); w2 = np.outer(w1, w1) + 1e-3
    out = np.zeros_like(img, float); wsum = np.zeros_like(img, float)
    ys = sorted(set(list(range(0, H - tile + 1, step)) + [H - tile])); xs = sorted(set(list(range(0, W - tile + 1, step)) + [W - tile]))
    for y0 in ys:
        for x0 in xs:
            t = img[y0:y0 + tile, x0:x0 + tile]
            out[y0:y0 + tile, x0:x0 + tile] += bragg_filter(t, a, width=3.0 * tile / 512 + 0.6) * w2; wsum[y0:y0 + tile, x0:x0 + tile] += w2
    return out / wsum


def find_atoms(img, a_cc=None, lattice_min=0.15, dopant_z=6.0, bg_z=3.0):
    """Atoms: Bragg-image maxima where the lattice explains >= lattice_min of the local contrast.
    Dopants: atom-sized bright spots (difference of Gaussians, robust z > dopant_z vs all spots)
    outside bright contamination (local background < median + bg_z MAD)."""
    img = np.asarray(img, float).squeeze(); H, W = img.shape
    a = a_cc or lattice_cc_px(img)
    tile = int(round(14 * a / 2)) * 2                           # ~14 C-C bonds per tile (128 px at a = 9 px)
    B = local_bragg(img, a, tile) if min(img.shape) >= 2 * tile else bragg_filter(img, a)
    win = max(3, int(round(0.4 * a)) * 2 - 1)
    pk = np.argwhere(B == ndi.maximum_filter(B, size=win))
    hp = ndi.gaussian_filter(img, 0.15 * a) - ndi.gaussian_filter(img, 2 * a)
    Bh = B - ndi.gaussian_filter(B, 2 * a)
    frac = ndi.gaussian_filter(Bh ** 2, 1.5 * a) / (ndi.gaussian_filter(hp ** 2, 1.5 * a) + 1e-12)
    g = ndi.gaussian_filter(img, a); gm = np.median(g); gs = 1.4826 * np.median(np.abs(g - gm)) + 1e-12
    gv = g[tuple(pk.T)]
    pk = pk[(frac[tuple(pk.T)] > lattice_min) & (gv > 0.7 * gm) & (gv < max(gm + 4 * gs, 1.4 * gm))]   # not in holes, not on contamination
    # centre-of-mass refinement on the lightly smoothed raw image
    sm = ndi.gaussian_filter(img, 0.15 * a); bg = ndi.gaussian_filter(img, 1.5 * a)
    R = max(1, int(round(0.3 * a))); yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; disc = (yy ** 2 + xx ** 2) <= R * R
    P = []
    for y, x in pk:
        if y < R or x < R or y >= H - R or x >= W - R: continue
        w = np.clip(sm[y - R:y + R + 1, x - R:x + R + 1] - bg[y, x], 0, None) * disc; s = w.sum()
        P.append((y + (w * yy).sum() / s, x + (w * xx).sum() / s) if s > 0 else (float(y), float(x)))
    P = np.array(P).reshape(-1, 2)
    # dopants
    D = ndi.gaussian_filter(img, 0.2 * a) - ndi.gaussian_filter(img, 0.7 * a)
    dp = np.argwhere(D == ndi.maximum_filter(D, size=win)); v = D[tuple(dp.T)]
    med = np.median(v); mad = 1.4826 * np.median(np.abs(v - med)) + 1e-12
    # contamination test: brightness of a ring 1.5-3 a around the spot (the spot itself excluded)
    sm2 = ndi.gaussian_filter(img, 0.3 * a); smed = np.median(sm2); smad = 1.4826 * np.median(np.abs(sm2 - smed)) + 1e-12
    rr = int(np.ceil(3 * a)); oy, ox = np.mgrid[-rr:rr + 1, -rr:rr + 1]; ring = (np.hypot(oy, ox) >= 1.5 * a) & (np.hypot(oy, ox) <= 3 * a)
    def ring_level(y, x):
        ys, xs = y + oy[ring], x + ox[ring]; ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
        return np.median(sm2[ys[ok], xs[ok]])
    cand = dp[v > med + dopant_z * mad]
    S = np.array([p for p in cand if ring_level(*p) < smed + bg_z * smad], float).reshape(-1, 2)
    cls = np.zeros(len(P), int)
    if len(S):
        if len(P):
            d, j = cKDTree(P).query(S)
            for k, (dd, jj) in enumerate(zip(d, j)):
                if dd < 0.4 * a: cls[jj] = 1; P[jj] = S[k]
            new = S[d >= 0.4 * a]
        else:
            new = S
        P = np.r_[P, new]; cls = np.r_[cls, np.ones(len(new), int)]
    return np.c_[P, cls], dict(a_cc_px=float(a), n_atoms=int(len(P)), n_dopants=int(cls.sum()))


def match(pred, ref, tol):
    """One-to-one matching within tol px: precision, recall, rms error; same for dopants (class 1)."""
    t = cKDTree(ref[:, :2]); d, j = t.query(pred[:, :2]); used = {}
    for i in np.argsort(d):
        if d[i] < tol and j[i] not in used: used[j[i]] = i
    tp = len(used)
    res = dict(precision=tp / len(pred), recall=tp / len(ref), rms_err_px=float(np.sqrt(np.mean([d[i] ** 2 for i in used.values()]))))
    ps = set(np.where(pred[:, 2] == 1)[0]); rs = set(np.where(ref[:, 2] == 1)[0])
    hit = sum(1 for r, i in used.items() if r in rs and i in ps)
    res.update(dopant_precision=hit / max(len(ps), 1), dopant_recall=hit / max(len(rs), 1), n_dopant_pred=len(ps), n_dopant_ref=len(rs))
    return res
