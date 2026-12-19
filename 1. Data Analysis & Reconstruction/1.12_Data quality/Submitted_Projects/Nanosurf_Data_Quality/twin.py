"""Small digital twin of tapping an AFM tip over etched silicon. Everything is known, so scores can be graded."""
import numpy as np
from scipy.ndimage import grey_dilation, gaussian_filter
from scipy.signal import lfilter

N, SIZE = 500, 1000.0                   # pixels, nm (same as the Nanosurf scans)

def surface(seed, rq=0.30, corr=7.0, hurst=0.6):
    """Isotropic self-affine surface on a 1 nm grid."""
    rng = np.random.default_rng(seed); n = int(SIZE)
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.rfftfreq(n), indexing="ij"))
    amp = (1 + (2 * np.pi * f * corr) ** 2) ** (-(1 + hurst) / 2)
    z = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((n, n))) * amp, s=(n, n)); return z / z.std() * rq

def tip_image(z, R, double=None):
    """Surface seen by a parabolic tip of radius R nm (morphological dilation)."""
    r = int(np.ceil(np.sqrt(2 * R * np.ptp(z)))); r = min(max(r, 1), 25)
    y, x = np.mgrid[-r:r + 1, -r:r + 1]; t = grey_dilation(z, structure=-(x * x + y * y) / (2 * R), mode="wrap")
    return t if not double else np.maximum(t, np.roll(t, double[:2], (0, 1)) - double[2])      # second apex: shift (y, x) nm, how much shorter nm

def scan(z, R=8.0, gain=1.0, noise=0.03, pink=0.03, hum=0.0, jumps=0.0, fringe=0.0, hyst=1.0, seed=0, blur=None, double=None):
    """Forward and backward image. gain: feedback gain (low = sluggish, high = rings and amplifies noise).
    blur: if given, use a first-order loop with this blur length in nm instead, as seen in the real scans."""
    rng = np.random.default_rng(seed + 10_000)
    t = tip_image(z, R, double)[::2, ::2]; ny, nx = t.shape
    # second-order loop: bandwidth grows with gain, damping falls
    wn = 0.9 * gain; zeta = max(0.06, 1.15 - 0.45 * gain); p = np.exp(-zeta * wn)
    wd = wn * np.sqrt(abs(1 - zeta ** 2)); a = [1, -2 * p * (np.cos(wd) if zeta < 1 else np.cosh(wd)), p * p]; g = [sum(a)]
    both = np.concatenate([t, t[:, ::-1]], 1).ravel()             # true time order: forward then backward
    m = both.size; w = rng.standard_normal(m)
    pk = np.fft.irfft(np.fft.rfft(rng.standard_normal(m)) / np.sqrt(np.maximum(np.arange(m // 2 + 1), 20)), m); pk /= pk.std()
    sens = noise * w + pink * pk
    if hum: sens = sens + hum * np.sin(2 * np.pi * 25 * np.arange(m) / (2 * nx) + rng.uniform(0, 6.28))     # 50 Hz at a 2 Hz line rate
    if blur: loop = np.fft.irfft(np.fft.rfft(both + sens) / (1 + 1j * np.fft.rfftfreq(m, 2.0) * blur), m)     # first order, exact in frequency
    else: loop = lfilter(g, a, both + sens)
    out = loop + 0.3 * noise * rng.standard_normal(m)
    o = out.reshape(ny, 2 * nx); f, b = o[:, :nx].copy(), o[:, nx:][:, ::-1].copy()
    if fringe:                                                     # laser interference: fixed in space, so in both directions
        s = fringe * np.sin(2 * np.pi * (np.arange(nx) / 18 + np.arange(ny)[:, None] / 300)); f += s; b += s
    if hyst: b = np.roll(b, int(round(hyst)), 1)
    if jumps:
        for i in np.where(rng.random(ny) < jumps)[0]: s = rng.normal(0, 1.5, nx // 50 + 1).repeat(50)[:nx]; f[i] += s; b[i] += s
    return f, b

def truth(f, z):
    """Two grades against the known surface, sharing no code with the score. height: 1 - error/variance, dominated by large features.
    detail: the same, averaged over four octaves of feature size, so small features count equally."""
    import afmq
    a, b = afmq.flatten(f), afmq.flatten(z[::2, ::2]); c = (slice(12, -12),) * 2
    l = min(range(-12, 13), key=lambda l: ((np.roll(a, l, 1) - b)[c] ** 2).mean()); a = np.roll(a, l, 1); g = lambda u, v: max(0.0, 1 - ((u - v)[c] ** 2).mean() / v[c].var())
    bp = lambda q, s: gaussian_filter(q, s) - gaussian_filter(q, 2 * s)
    return dict(height=g(a, b), detail=float(np.mean([g(bp(a, s), bp(b, s)) for s in (.6, 1.2, 2.4, 4.8)])))
