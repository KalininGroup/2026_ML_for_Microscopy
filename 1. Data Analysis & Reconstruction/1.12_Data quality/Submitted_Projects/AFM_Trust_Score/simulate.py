"""Simulated AFM scans with a known true surface, used only to check the score."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, grey_dilation

DEFECTS = ("noise", "blunt_tip", "line_jumps", "scars", "interference", "slow_feedback")


def surface(n=256, rms=0.15, hurst=0.7, corr_px=25, rng=None):
    """Self-affine rough surface (nm), like polished silicon."""
    rng = np.random.default_rng(rng)
    k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None])
    amp = (1 + (2 * np.pi * k * corr_px) ** 2) ** (-(1 + hurst) / 2)
    z = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * amp).real
    return (z - z.mean()) / z.std() * rms


def scan(z, noise=0.02, blunt_tip=0.0, line_jumps=0.0, scars=0, interference=0.0, slow_feedback=0.0,
         lag_px=1.5, rng=None):
    """Trace and retrace of surface z. Lengths in nm (vertical) and px (lateral)."""
    rng = np.random.default_rng(rng)
    n = z.shape[0]
    rms = z.std()
    if blunt_tip > 0:                                   # parabolic tip of growing radius
        h = int(min(12, np.ceil(blunt_tip)))
        yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
        z = grey_dilation(z, structure=-(xx ** 2 + yy ** 2) * rms / blunt_tip ** 2)
        z = z - z.mean()
    freq = np.fft.rfftfreq(n)
    move = lambda a, d: np.fft.irfft(np.fft.rfft(a, axis=1) * np.exp(-2j * np.pi * freq * d), n, axis=1)
    f, b = move(z, lag_px / 2), move(z, -lag_px / 2)
    if slow_feedback > 0:                               # each pass is smeared along its own direction
        kern = np.exp(-np.arange(n) / slow_feedback); kern /= kern.sum()
        K = np.fft.rfft(kern)
        f = np.fft.irfft(np.fft.rfft(f, axis=1) * K, n, axis=1)
        b = np.fft.irfft(np.fft.rfft(b, axis=1) * np.conj(K), n, axis=1)
    f = f + noise * rng.standard_normal(f.shape)
    b = b + noise * rng.standard_normal(b.shape)
    if interference > 0:                                # mains hum: phase drifts from line to line
        x = np.arange(n)
        ph = rng.uniform(0, 6.28) + np.cumsum(rng.normal(0.7, 0.05, 2 * n))
        f = f + interference * np.sin(2 * np.pi * x / 23 + ph[::2, None])
        b = b + interference * np.sin(-2 * np.pi * x / 23 + ph[1::2, None])
    if line_jumps > 0:
        j = rng.normal(0, line_jumps, (n, 1))
        f, b = f + j, b + j
    for a in (f, b):
        for _ in range(int(scars)):
            y, x0, w = rng.integers(1, n - 1), rng.integers(0, n * 3 // 4), rng.integers(n // 8, n // 2)
            a[y, x0:x0 + w] += rng.choice([-1, 1]) * rng.uniform(5, 10) * rms
    return f, b


LADDER = {                                              # five levels, from harmless to severe
    "noise": [0.01, 0.04, 0.10, 0.25, 0.60],
    "blunt_tip": [0, 2, 4, 7, 11],
    "line_jumps": [0, 0.05, 0.12, 0.30, 0.80],
    "scars": [0, 4, 12, 30, 70],
    "interference": [0, 0.04, 0.10, 0.25, 0.60],
    "slow_feedback": [0, 2, 5, 12, 30],
}
