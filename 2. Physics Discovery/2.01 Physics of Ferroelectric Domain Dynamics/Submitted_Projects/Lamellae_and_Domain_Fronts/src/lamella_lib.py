"""Shared test: is the front more likely to move along the lamellae than across them?"""

import numpy as np
from scipy.ndimage import (
    distance_transform_edt as edt,
    gaussian_filter as gf,
    uniform_filter as uf,
    median_filter as mf,
)
from front_model import steps, topo


def analyse(X, H, t, px, name, seed=0):
    C = np.stack([mf((gf(x, 0.7) > 0).astype(np.uint8), 3) for x in X]).astype(int)
    if C[0].mean() < C[-1].mean():
        C = 1 - C
    S, T = steps(C)
    n = len(S)
    print(
        f"== {name}: old-state fraction {S[0].mean():.2f} -> {S[-1].mean():.2f}; pixels not following a single step {np.mean(np.abs(S-C)):.3f}"
    )
    B = np.ones(S[0].shape, bool)
    B[:6] = B[-6:] = 0
    B[:, :6] = B[:, -6:] = 0
    G = []
    for i in range(n - 1):
        s = S[i]
        D = edt(s)
        m = s & B & (D <= 2)
        ny, nx = np.gradient(gf(s.astype(float), 2))
        ph = np.arctan2(ny, nx)
        yy, xx = np.where(m)
        G.append(
            np.c_[ph[m], uf(s.astype(float), 11)[m], ~S[i + 1][m], yy, xx, np.full(m.sum(), t[i + 1] - t[i]), D[m] <= 1]
        )
    G = np.concatenate(G)
    y = G[:, 2]
    q = np.quantile(G[:, 1], np.linspace(0, 1, 7))
    q[-1] += 1
    Y = G[:, 3].astype(int)
    Xx = G[:, 4].astype(int)

    def al(h):
        tp = topo(h)
        return np.cos(2 * (G[:, 0] - tp[2][Y, Xx])) * tp[3][Y, Xx]

    def ratio(a, ix=slice(None)):
        a = a[ix]
        g = G[ix, 1]
        z = y[ix]
        u = v = 0
        for k in range(6):
            m = (g >= q[k]) & (g < q[k + 1])
            l = m & (a < -0.4)
            c = m & (a > 0.4)
            if l.sum() < 20 or c.sum() < 20:
                continue
            w = l.sum() * c.sum() / (l.sum() + c.sum())
            u += w * z[l].mean()
            v += w * z[c].mean()
        return u / v if v else np.nan

    a = al(H)
    b = (Y // 24) * 100 + Xx // 24
    U = np.unique(b)
    ix = {k: np.where(b == k)[0] for k in U}
    r = np.random.default_rng(seed)
    bs = [ratio(a, np.concatenate([ix[k] for k in r.choice(U, len(U))])) for _ in range(200)]
    nl = [ratio(al(np.roll(H, r.integers(40, 200, 2), (0, 1)))) for _ in range(40)]
    print(
        "along/across ratio %.2f CI %s | shifted relief median %.2f 95%% %s max %.2f | front px along %d across %d blocks %d"
        % (
            ratio(a),
            np.nanpercentile(bs, [2.5, 97.5]).round(2),
            np.nanmedian(nl),
            np.nanpercentile(nl, [2.5, 97.5]).round(2),
            np.nanmax(nl),
            (a < -0.4).sum(),
            (a > 0.4).sum(),
            len(U),
        )
    )
    e = G[:, 6] > 0
    for nm, m in (("along", a < -0.4), ("across", a > 0.4)):
        m = m & e
        print("  front speed %s: %.2f nm/min" % (nm, px * y[m].sum() / G[m, 5].sum()))
    A = S[:, B].sum(1) * (px / 1000) ** 2
    h = np.interp(-A[0] / 2, -A, t)
    print("  time to halve area %.0f min" % h if A[-1] < A[0] / 2 else "  not halved")
    return S


def period(h, px):  # dominant lamella spacing from blocks' autocorrelation across lamellae
    tp = topo(h)
    hp = gf(h, 1) - gf(h, 12)
    o = []
    for i in range(6, h.shape[0] - 54, 24):
        for j in range(6, h.shape[1] - 54, 24):
            w = hp[i : i + 48, j : j + 48]
            co = tp[3][i : i + 48, j : j + 48].mean()
            if co < 0.6:
                continue
            F = abs(np.fft.fft2((w - w.mean()) * np.outer(np.hanning(48), np.hanning(48)), (192, 192))) ** 2
            f = np.fft.fftfreq(192)
            k = np.hypot(*np.meshgrid(f, f, indexing="ij"))
            F[(k < 1 / 24) | (k > 1 / 3)] = 0
            p = np.unravel_index(F.argmax(), F.shape)
            o.append((px / k[p], F.max() / F.sum()))
    o = np.array(o)
    return o
