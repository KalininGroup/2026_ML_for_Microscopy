import numpy as np
from scipy.ndimage import gaussian_filter
from feat2 import load, fshift, cases, labels, beam_rule

def best_shift(a, b, R):
    A = np.fft.fft2(a - a.mean()); B = np.fft.fft2(b - b.mean())
    c = np.fft.fftshift(np.fft.ifft2(A * np.conj(B)).real); n = c.shape[0] // 2; m = c.shape[1] // 2
    w = c[n - R:n + R + 1, m - R:m + R + 1]
    y, x = np.unravel_index(w.argmax(), w.shape)
    def par(v): d = v[0] - 2 * v[1] + v[2]; return 0 if d == 0 else 0.5 * (v[0] - v[2]) / d
    dy = par(w[y - 1:y + 2, x]) if 0 < y < 2 * R else 0; dx = par(w[y, x - 1:x + 2]) if 0 < x < 2 * R else 0
    return np.array([x - R + dx, y - R + dy])

def pair_stats(k, R=6):
    c, f, px = load(k); N = float(c['counts_per_px'])
    mu = f.mean((1, 2), keepdims=True); g = f / mu
    rel = px - px[0]; n = f.shape[1]
    out = []
    for i in range(4):
        d = rel[i + 1] - rel[i]
        b = fshift(g[i + 1], *d)                     # frame i+1 in frame i's specimen coords
        t = int(np.ceil(np.abs(d).max())) + R + 3
        a_c = g[i][t:-t, t:-t]; b_c = b[t:-t, t:-t]
        s = best_shift(gaussian_filter(a_c, 0.7), gaussian_filter(b_c, 0.7), R)
        b2 = fshift(g[i + 1], *(d + s))[t:-t, t:-t]
        var = (a_c + b2) / N                          # Poisson in normalised units (mean counts N)
        chi0 = float(np.mean((a_c - b_c) ** 2 / var)); chi = float(np.mean((a_c - b2) ** 2 / var))
        # contrast change: ratio of std of the low-passed images
        con = float(np.std(gaussian_filter(b2, 1)) / (np.std(gaussian_filter(a_c, 1)) + 1e-9))
        out.append(dict(s=s, chi0=chi0, chi=chi, con=con))
    return out
