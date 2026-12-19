"""Pattern 2 (textured SEM): collaborative patch filtering for horizontally correlated noise. NumPy only."""
import numpy as np


def _dct(n):
    k = np.arange(n)[:, None]
    m = np.arange(n)[None, :]
    d = np.sqrt(2 / n) * np.cos(np.pi * (2 * m + 1) * k / (2 * n))
    d[0] /= np.sqrt(2)
    return d


def _haar(n):
    h = np.array([[1.0]])
    while len(h) < n:
        h = np.vstack([np.kron(h, [1, 1]), np.kron(np.eye(len(h)), [1, -1])]) / np.sqrt(2)
    return h


def smooth(a, sy, sx):
    for axis, s in ((0, sy), (1, sx)):
        if s <= 0:
            continue
        r = int(3 * s + 1)
        k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * s * s))
        k /= k.sum()
        pad = [(r, r) if i == axis else (0, 0) for i in range(2)]
        a = np.apply_along_axis(np.convolve, axis, np.pad(a, pad, mode="reflect"), k, "valid")
    return a


def noise_autocorr(img):
    """Autocovariance of the noise along x. Rows are independent, so the highest vertical
    frequencies hold noise only and give its horizontal spectrum."""
    h, w = img.shape
    F = np.fft.fft2(img - img.mean())
    ky = np.abs(np.fft.fftfreq(h))
    P = np.median(np.abs(F[ky > 0.35]) ** 2, axis=0) / (np.log(2) * h * w)
    return np.real(np.fft.ifft(P))


def _box(a, ph, pw):
    """Sum over every ph x pw window (top-left indexed)."""
    c = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    np.cumsum(np.cumsum(a, 0), 1, out=c[1:, 1:])
    return c[ph:, pw:] - c[:-ph, pw:] - c[ph:, :-pw] + c[:-ph, :-pw]


def _match(guide, ph, pw, step, group, dys, dxs):
    """For every reference patch, the positions of the `group` most similar patches."""
    H, W = guide.shape
    ry = np.unique(np.r_[np.arange(0, H - ph + 1, step), H - ph])
    rx = np.unique(np.r_[np.arange(0, W - pw + 1, step), W - pw])
    offs = [(dy, dx) for dy in dys for dx in dxs]
    D = np.full((len(offs), len(ry), len(rx)), np.inf, np.float32)
    for i, (dy, dx) in enumerate(offs):
        y0, y1 = max(0, -dy), min(H, H - dy)
        x0, x1 = max(0, -dx), min(W, W - dx)
        d = (guide[y0:y1, x0:x1] - guide[y0 + dy:y1 + dy, x0 + dx:x1 + dx]) ** 2
        b = _box(d, ph, pw)
        iy = np.nonzero((ry >= y0) & (ry - y0 < b.shape[0]))[0]
        ix = np.nonzero((rx >= x0) & (rx - x0 < b.shape[1]))[0]
        D[i][np.ix_(iy, ix)] = b[np.ix_(ry[iy] - y0, rx[ix] - x0)]
        if dy == 0 and dx == 0:
            D[i] = -1
    D = D.reshape(len(offs), -1)
    best = np.argpartition(D, group - 1, axis=0)[:group].T
    valid = np.isfinite(np.take_along_axis(D.T, best, 1))
    o = np.array(offs)
    Ry, Rx = np.meshgrid(ry, rx, indexing="ij")
    py = Ry.ravel()[:, None] + o[best, 0]
    px = Rx.ravel()[:, None] + o[best, 1]
    py = np.where(valid, py, Ry.ravel()[:, None])      # not enough neighbours: repeat the reference
    px = np.where(valid, px, Rx.ravel()[:, None])
    return py, px


def _collaborate(noisy, py, px, ph, pw, var, pilot, thr):
    H, W = noisy.shape
    Dy, Dx, Dg = _dct(ph), _dct(pw), _haar(py.shape[1])
    yy = np.arange(ph)[:, None]
    xx = np.arange(pw)[None, :]
    out = np.zeros(H * W)
    wsum = np.zeros(H * W)
    win = np.outer(np.kaiser(ph, 2.0), np.kaiser(pw, 2.0))
    for s in range(0, len(py), 1500):
        idx = (py[s:s + 1500, :, None, None] + yy) * W + (px[s:s + 1500, :, None, None] + xx)

        def forward(img):
            c = Dy @ img.ravel()[idx] @ Dx.T
            return np.einsum("gk,nkij->ngij", Dg, c)

        C = forward(noisy)
        if pilot is None:
            keep = np.abs(C) > thr * np.sqrt(var)
            keep[:, 0, 0, 0] = True
            C = C * keep
            energy = (keep * var).sum((1, 2, 3))
        else:
            P = forward(pilot) ** 2
            gain = P / (P + thr * var)
            gain[:, 0, 0, 0] = 1
            C = C * gain
            energy = (gain ** 2 * var).sum((1, 2, 3))
        C = np.einsum("gk,ngij->nkij", Dg, C)
        patches = Dy.T @ C @ Dx
        weight = (1 / np.maximum(energy, 1e-9))[:, None, None, None] * win
        out += np.bincount(idx.ravel(), (patches * weight).ravel(), H * W)
        wsum += np.bincount(idx.ravel(), np.broadcast_to(weight, patches.shape).ravel(), H * W)
    return (out / wsum).reshape(H, W)


def denoise(img, ph=8, pw=16, group=32, thr=2.7, mu=1.0, guide_sigma=(1.0, 3.0), step=3):
    r = noise_autocorr(img)
    cov = r[np.abs(np.subtract.outer(np.arange(pw), np.arange(pw)))]
    Dx = _dct(pw)
    var = np.einsum("ij,jk,ik->i", Dx, cov, Dx)          # noise variance of each horizontal DCT term
    var = np.maximum(var, 1e-8)[None, :]
    var = np.broadcast_to(var, (ph, pw))
    dys = sorted(set(range(-4, 5)) | {s * d for s in (-1, 1) for d in (35, 36, 37, 38, 71, 72, 73, 74, 75, 145, 146, 147, 148, 149)})
    dxs = list(range(-48, 49, 3))
    guide = smooth(img, *guide_sigma)
    py, px = _match(guide, ph, pw, step, group, dys, dxs)
    basic = _collaborate(img, py, px, ph, pw, var, None, thr)
    py, px = _match(smooth(basic, 0.5, 1.0), ph, pw, step, group, dys, dxs)
    return _collaborate(img, py, px, ph, pw, var, basic, mu)
