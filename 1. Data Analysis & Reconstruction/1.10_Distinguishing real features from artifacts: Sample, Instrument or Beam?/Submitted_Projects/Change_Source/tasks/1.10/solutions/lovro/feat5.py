import numpy as np
from scipy.ndimage import gaussian_filter
from feat2 import load, fshift, cases, labels, beam_rule

UP = 4
def xcorr_up(a, b, up=UP):
    a = (a - a.mean()) / a.std(); b = (b - b.mean()) / b.std()
    F = np.fft.fftshift(np.fft.fft2(a) * np.conj(np.fft.fft2(b)))
    n, m = F.shape; P = np.zeros((n * up, m * up), complex)
    P[(n * up - n) // 2:(n * up - n) // 2 + n, (m * up - m) // 2:(m * up - m) // 2 + m] = F
    C = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(P)).real) * up * up / a.size
    return C   # centre at (n*up//2, m*up//2), grid step 1/up px

def pair_feats(k, R=6, tol_nm=0.095):
    c, f, px = load(k); N = float(c['counts_per_px']); pa = float(c['pixel_A'])
    g = f / f.mean((1, 2), keepdims=True); rel = px - px[0]
    tol_px = max(tol_nm * 10 / pa, 0.5)
    out = []
    for i in range(len(g) - 1):
        d = rel[i + 1] - rel[i]; t = int(np.ceil(np.abs(d).max())) + R + 3
        a = gaussian_filter(g[i], 0.7)[t:-t, t:-t]; b = gaussian_filter(fshift(g[i + 1], *d), 0.7)[t:-t, t:-t]
        if a.shape[0] % 2: a = a[:-1, :-1]; b = b[:-1, :-1]
        C = xcorr_up(a, b); cy, cx = C.shape[0] // 2, C.shape[1] // 2
        W = C[cy - R * UP:cy + R * UP + 1, cx - R * UP:cx + R * UP + 1]
        yy, xx = (np.mgrid[:W.shape[0], :W.shape[1]] - R * UP) / UP
        rr = np.hypot(xx, yy)
        c_best = W.max()
        y, x = np.unravel_index(W.argmax(), W.shape); s = np.array([xx[y, x], yy[y, x]])
        # unlogged drift: the best match lies further than the stage readout allows (0.02 nm per frame -> 3.4 sigma of a
        # pair = 0.095 nm) AND is clearly better than the match at the logged position (a lattice-equivalent peak is not)
        c_log0 = W[rr <= 1.0].max()
        c_log = c_best if np.hypot(*s) <= tol_px else c_log0
        b2 = fshift(g[i + 1], *(d + s))[t:-t, t:-t]; a2 = g[i][t:-t, t:-t]
        var = np.maximum(gaussian_filter(a2 + b2, 2), 0.05) / N
        chi = float(np.mean((a2 - b2) ** 2 / var))
        out.append(dict(c_log=float(c_log), c_log0=float(c_log0), c_best=float(c_best), s=s, chi=chi, dist_nm=float(np.hypot(*s)) * pa / 10))
    return out
