import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from feat2 import load, fshift, cases, labels, beam_rule

def xcorr_map(a, b):
    a = (a - a.mean()) / a.std(); b = (b - b.mean()) / b.std()
    return np.fft.fftshift(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real) / a.size

def pair_feats(k, R=6, tol_nm=0.095):
    """for each consecutive pair, after the logged move: how well the logged position (within readout error r0 px)
    explains the frames compared with the best shift within R px; and the change left, in noise units"""
    c, f, px = load(k); N = float(c['counts_per_px']); g = f / f.mean((1, 2), keepdims=True); rel = px - px[0]
    out = []
    for i in range(4):
        d = rel[i + 1] - rel[i]; t = int(np.ceil(np.abs(d).max())) + R + 3
        a = gaussian_filter(g[i], 0.7)[t:-t, t:-t]; b = gaussian_filter(fshift(g[i + 1], *d), 0.7)[t:-t, t:-t]
        C = xcorr_map(a, b); n0, m0 = C.shape[0] // 2, C.shape[1] // 2
        win = C[n0 - R:n0 + R + 1, m0 - R:m0 + R + 1]
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
        near = np.hypot(xx, yy) <= 1.1                       # the logged position, to the nearest pixel
        c_log0 = win[near].max(); c_best = win.max()
        y, x = np.unravel_index(win.argmax(), win.shape)
        def par(v): dd = v[0] - 2 * v[1] + v[2]; return 0.0 if dd == 0 else 0.5 * (v[0] - v[2]) / dd
        sy = par(win[y - 1:y + 2, x]) if 0 < y < 2 * R else 0.0; sx = par(win[y, x - 1:x + 2]) if 0 < x < 2 * R else 0.0
        s = np.array([x - R + sx, y - R + sy])
        dist_nm = float(np.hypot(*s)) * float(c['pixel_A']) / 10
        # unlogged drift: further than the stage readout allows (0.02 nm per frame -> 3.4 sigma of a pair = 0.095 nm)
        # and a clearly better match than at the logged position (a lattice-equivalent peak is not)
        c_log = c_best if dist_nm <= tol_nm else c_log0
        s = np.round(s)
        b2 = fshift(g[i + 1], *(d + s))[t:-t, t:-t]; a2 = g[i][t:-t, t:-t]
        var = np.maximum(gaussian_filter(a2 + b2, 2), 0.05) / N
        chi = float(np.mean((a2 - b2) ** 2 / var))
        out.append(dict(c_log=float(c_log), c_best=float(c_best), s=s, chi=chi, dist_nm=dist_nm))
    return out
