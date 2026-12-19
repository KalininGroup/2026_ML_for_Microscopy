"""numpy forward model of TEM-view's Ronchigram (js/techniques.js Ronch.compute): I = |FFT[film * IFFT(A e^{-i chi})]|^2.
Units: Angstrom for defocus C1 / A1 / B2 / A2 / C3 / A3; angles in degrees (A1a, B2a, A2a, A3a in the knob convention).
"""
import numpy as np

N = 512
AP = 0.045
THMAX = max(0.065, AP * 1.25)
W = 256


def wavelength_A(kV=200.0):
    return 12.2643 / np.sqrt(kV * 1e3 * (1 + 0.97845e-6 * kV * 1e3))


def mulberry32_stream(seed, count):
    """P.mulberry32: vectorised (state is an arithmetic progression)."""
    i = np.arange(1, count + 1, dtype=np.uint64)
    a = ((np.uint64(seed & 0xFFFFFFFF) + i * np.uint64(0x6D2B79F5)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    t = (a ^ (a >> np.uint32(15))) * (a | np.uint32(1))
    t = ((t + (t ^ (t >> np.uint32(7))) * (t | np.uint32(61))) ^ t)
    return ((t ^ (t >> np.uint32(14))).astype(np.float64)) / 4294967296.0


def _blur(a, s):
    R = int(np.ceil(3 * s))
    k = np.exp(-0.5 * (np.arange(-R, R + 1) / s) ** 2)
    k /= k.sum()
    out = a
    for axis in (1, 0):
        acc = np.zeros_like(out)
        for d, kv in zip(range(-R, R + 1), k):
            acc += kv * np.roll(out, -d, axis=axis)  # out[x + d]
        out = acc
    return out


_FILM = {}


def film(lam):
    dx = lam / (2 * THMAX)
    if dx not in _FILM:
        a = (mulberry32_stream(99, N * N) - 0.5).reshape(N, N)
        a = _blur(a, 0.75 / dx)
        a -= a.mean()
        a *= 0.45 / np.sqrt((a * a).mean())
        _FILM[dx] = a
    return _FILM[dx]


def _grid(lam):
    dx = lam / (2 * THMAX)
    f = np.fft.fftfreq(N, d=dx)  # (i<n/2 ? i : i-n)/(n dx)
    return np.meshgrid(f, f)  # kx varies along axis 1 (x), ky along axis 0 (y)


def chi_full(kx, ky, lam, C1, C3, A1, A1a, A2, A2a, B2, B2a, A3, A3a):
    D = np.pi / 180
    t2 = lam * lam * (kx * kx + ky * ky)
    th = np.sqrt(t2)
    ph = np.arctan2(ky, kx)
    v = (0.5 * t2 * (C1 + A1 * np.cos(2 * (ph - A1a * D)))
         + (th * t2 / 3) * (A2 * np.cos(3 * (ph - A2a * D)) + 3 * B2 * np.cos(ph - B2a * D))
         + 0.25 * t2 * t2 * (C3 + A3 * np.cos(4 * (ph - A3a * D))))
    return (2 * np.pi / lam) * v


def ronchigram(C1, C3, A1, A1a, A2, A2a, B2, B2a, A3, A3a, kV=200.0, inverse_first=True):
    lam = wavelength_A(kV)
    dx = lam / (2 * THMAX)
    kx, ky = _grid(lam)
    k = np.hypot(kx, ky)
    Ap = np.clip((AP / lam - k) * N * dx + 0.5, 0, 1)
    c = chi_full(kx, ky, lam, C1, C3, A1, A1a, A2, A2a, B2, B2a, A3, A3a)
    psik = Ap * np.exp(-1j * c)
    psir = np.fft.ifft2(psik) if inverse_first else np.fft.fft2(psik)
    psir = psir * np.exp(1j * film(lam))
    I = np.abs(np.fft.fft2(psir) if inverse_first else np.fft.ifft2(psir)) ** 2
    return _resample(I, lam, dx)


_RS = {}


def _resample(I, lam, dx):
    key = dx
    if key not in _RS:
        thD = AP * 1.08
        t = ((np.arange(W) + 0.5) / W * 2 - 1) * thD
        tx, ty = np.meshgrid(t, t)
        fx, fy = tx / lam * N * dx, ty / lam * N * dx
        x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        _RS[key] = (x0, y0, fx - x0, fy - y0, np.hypot(tx, ty) <= AP)
    x0, y0, ax, ay, m = _RS[key]
    g = lambda x, y: I[(y + N) % N, (x + N) % N]
    out = (g(x0, y0) * (1 - ax) + g(x0 + 1, y0) * ax) * (1 - ay) + (g(x0, y0 + 1) * (1 - ax) + g(x0 + 1, y0 + 1) * ax) * ay
    return np.where(m, out, 0.0).astype(np.float32)


def ncc(a, b, mask=None):
    if mask is None:
        mask = (a != 0) | (b != 0)
    x, y = a[mask] - a[mask].mean(), b[mask] - b[mask].mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-30))
