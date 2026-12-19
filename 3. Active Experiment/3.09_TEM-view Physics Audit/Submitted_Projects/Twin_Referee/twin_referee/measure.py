"""Measuring tools: plain NumPy on the arrays a microscope would give. No AI, and nothing read from the simulator's internals."""
import numpy as np


def find_spots(pattern, k_px, g_min, g_max, n_max=24, r=5):
    """Brightest separate spots between g_min and g_max (1/A): [(row, col, g)]."""
    p = np.array(pattern, float)
    n = p.shape[0]
    c = n / 2 - 0.5
    yy, xx = np.mgrid[:n, :n]
    g = np.hypot(yy - c, xx - c) * k_px
    q = np.where((g > g_min) & (g < g_max), p, 0.0)
    out = []
    for _ in range(n_max):
        i, j = np.unravel_index(np.argmax(q), q.shape)
        if q[i, j] <= 0:
            break
        if r <= i < n - r and r <= j < n - r:
            out.append((int(i), int(j), float(g[i, j])))
        q[max(0, i - 2 * r):i + 2 * r + 1, max(0, j - 2 * r):j + 2 * r + 1] = 0
    return out


def _window(pattern, i, j, r):
    w = np.array(pattern, float)[i - r:i + r + 1, j - r:j + r + 1]
    edge = np.concatenate([w[0], w[-1], w[:, 0], w[:, -1]])
    return w - np.median(edge)


def spot_sum(pattern, i, j, r=5):
    """Intensity around a spot, minus the background at the window's edge."""
    return float(_window(pattern, i, j, r).sum())


def spot_centre(pattern, i, j, r=3):
    """Centre of mass of a spot (row, col), to a fraction of a pixel."""
    w = np.clip(_window(pattern, i, j, r), 0, None)
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return i + float((w * y).sum() / w.sum()), j + float((w * x).sum() / w.sum())


def peak_counts(spectrum, kev_per_bin, centre, half):
    """Counts in an X-ray peak, minus the background on both sides."""
    s = np.array(spectrum, float)
    d = np.abs((np.arange(len(s)) + 0.5) * kev_per_bin - centre)
    on, off = d <= half, (d > half) & (d <= 1.6 * half)
    return float(s[on].sum() - s[off].mean() * on.sum())


def repeat_noise(a, b):
    """Noise of one image, relative to its mean, from two images of the same area."""
    a, b = np.array(a, float), np.array(b, float)
    return float(np.std(a - b) / np.sqrt(2) / a.mean())


def power_spectrum(image):
    """Centred power spectrum of an image (mean removed, Hann window)."""
    x = np.array(image, float)
    n = x.shape[0]
    w = np.hanning(n)
    return np.abs(np.fft.fftshift(np.fft.fft2((x - x.mean()) / x.mean() * w[:, None] * w[None, :]))) ** 2


def ring_profile(p, px_A, stat=np.median):
    """Azimuthal profile of a power spectrum: spatial frequency (1/A), value. The median ignores lattice spots."""
    n = p.shape[0]
    yy, xx = np.mgrid[:n, :n] - n // 2
    r = np.round(np.hypot(yy, xx)).astype(int).ravel()
    order = np.argsort(r, kind="stable")
    cuts = np.searchsorted(r[order], np.arange(1, n // 2))
    parts = np.split(p.ravel()[order], cuts)[:n // 2]
    return np.arange(n // 2) / (n * px_A), np.array([stat(q) if len(q) else np.nan for q in parts])


def fit_defocus(image, px_A, lam_A, Cs_A, search_A=(100, 4000), k_range=(0.06, 0.42)):
    """Underfocus (A, positive number) whose contrast transfer function best matches the Thon rings, and the match (0-1)."""
    k, v = ring_profile(power_spectrum(image), px_A)
    ok = (k > k_range[0]) & (k < k_range[1]) & (v > 0)
    k, y = k[ok], np.log(v[ok])
    flat = lambda q: q - np.polyval(np.polyfit(k, q, 4), k)
    y = flat(y)
    best = (-1.0, np.nan)
    for step, span in ((10.0, None), (0.5, 15.0)):
        grid = np.arange(*search_A, step) if span is None else np.arange(best[1] - span, best[1] + span, step)
        for z in grid:
            chi = np.pi * lam_A * -z * k**2 + 0.5 * np.pi * Cs_A * lam_A**3 * k**4
            m = flat(np.log(np.sin(chi) ** 2 + 0.03))
            c = float((y * m).sum() / np.sqrt((y**2).sum() * (m**2).sum()))
            if c > best[0]:
                best = (c, float(z))
    return best[1], best[0]


def lattice_peaks(image, px_A, g, n=6, tol=0.03):
    """Power in the n strongest separate peaks of the power spectrum near spatial frequency g (1/A)."""
    p = power_spectrum(image)
    m = p.shape[0]
    yy, xx = np.mgrid[:m, :m] - m // 2
    f = np.hypot(yy, xx) / (m * px_A)
    q = np.where(np.abs(f - g) < tol, p, 0)
    out = 0.0
    for _ in range(n):
        i, j = np.unravel_index(np.argmax(q), q.shape)
        out += p[max(0, i - 2):i + 3, max(0, j - 2):j + 3].sum()
        q[max(0, i - 4):i + 5, max(0, j - 4):j + 5] = 0
    return float(out)
