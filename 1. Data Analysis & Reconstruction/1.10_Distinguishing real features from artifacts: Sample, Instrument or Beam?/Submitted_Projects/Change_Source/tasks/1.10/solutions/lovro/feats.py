import numpy as np
from scipy.ndimage import median_filter
from skimage.registration import phase_cross_correlation

def polar_psd(f, nr=20, na=8):
    a = f - f.mean(); n = a.shape[0]
    w = np.hanning(n); P = np.abs(np.fft.fftshift(np.fft.fft2(a * np.outer(w, w)))) ** 2
    y, x = np.mgrid[:n, :n] - n // 2; r = np.hypot(x, y); ph = np.arctan2(y, x) % np.pi
    ok = (r >= 2) & (r < n // 2)
    ri = np.minimum(((r[ok] - 2) / (n // 2 - 2) * nr).astype(int), nr - 1); ai = np.minimum((ph[ok] / np.pi * na).astype(int), na - 1)
    key = ri * na + ai
    s = np.bincount(key, P[ok], nr * na); c = np.bincount(key, minlength=nr * na)
    return np.log(s / np.maximum(c, 1) + 1e-12), c

def psd_dist(frames):
    L, c = zip(*[polar_psd(f) for f in frames]); L = np.array(L); c = c[0]
    w = np.maximum(c, 1)            # var(log mean of N exponentials) ~ 1/N
    n = len(L); D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            D[i, j] = np.mean((L[i] - L[j]) ** 2 * w) / 2.0   # ~1 for pure noise
    return D, L

def shifts(frames):
    out = [np.zeros(2)]
    for i in range(1, len(frames)):
        s, _, _ = phase_cross_correlation(frames[0], frames[i], upsample_factor=20, normalization=None)
        out.append(-s[::-1])
    return np.array(out)
