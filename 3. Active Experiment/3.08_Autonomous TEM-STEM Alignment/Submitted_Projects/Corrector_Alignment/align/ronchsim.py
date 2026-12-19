# numpy copy of TEM-view's Ronchigram (js/techniques.js Ronch.compute), for training data.
# units like the knobs: C1, A1, B2, A2 in nm, C3 and A3 in um, angles in degrees.
import numpy as np

LAM = 0.025079  # A, 200 kV
N = 512
W = 256


def mulberry32(a):
    a &= 0xFFFFFFFF
    out = []
    def imul(x, y):
        return (x * y) & 0xFFFFFFFF
    while True:
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = imul(a ^ (a >> 15), 1 | a)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & 0xFFFFFFFF) ^ t
        yield ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296


def blur(a, s):
    R = int(np.ceil(3 * s))
    i = np.arange(-R, R + 1)
    k = np.exp(-0.5 * i**2 / s**2)
    k /= k.sum()
    t = sum(k[j] * np.roll(a, -(i[j]), axis=1) for j in range(len(i)))
    return sum(k[j] * np.roll(t, -(i[j]), axis=0) for j in range(len(i)))


def film(dx, seed=99, rms=0.45, rng=None):
    # seed 99 is the twin's own film. pass rng for a random film instead
    if rng is None:
        g = mulberry32(seed)
        a = np.array([next(g) for _ in range(N * N)]).reshape(N, N) - 0.5
    else:
        a = rng.random((N, N)) - 0.5
    a = blur(a, 0.75 / dx)
    a -= a.mean()
    return a * rms / np.sqrt((a**2).mean())


def chi(tx, ty, ab):
    # tx, ty scattering angles in rad. ab: dict of true optics in knob units
    t2 = tx**2 + ty**2
    th = np.sqrt(t2)
    ph = np.arctan2(ty, tx)
    d = np.pi / 180
    C1 = ab["C1"] * 10
    C3 = ab["C3"] * 1e4
    v = (0.5 * t2 * (C1 + ab["A1"] * 10 * np.cos(2 * (ph - ab["A1a"] * d)))
         + th * t2 / 3 * (ab["A2"] * 10 * np.cos(3 * (ph - ab["A2a"] * d)) + 3 * ab["B2"] * 10 * np.cos(ph - ab["B2a"] * d))
         + 0.25 * t2**2 * (C3 + ab["A3"] * 1e4 * np.cos(4 * (ph - ab["A3a"] * d))))
    return 2 * np.pi / LAM * v


def geometry(ap_mrad):
    ap = ap_mrad * 1e-3
    dx = LAM / (2 * max(0.065, ap * 1.25))
    return ap, dx


def ronch(ab, ap_mrad=45, phase=None):
    ap, dx = geometry(ap_mrad)
    if phase is None:
        phase = film(dx)
    f = np.fft.fftfreq(N, dx)
    kx, ky = np.meshgrid(f, f)
    k = np.hypot(kx, ky)
    A = np.clip((ap / LAM - k) * N * dx + 0.5, 0, 1)
    c = chi(kx * LAM, ky * LAM, ab)
    probe = np.fft.ifft2(A * np.exp(-1j * c))
    psi = np.fft.fft2(probe * np.exp(1j * phase))
    I = np.abs(psi)**2

    # resample onto the 256 x 256 detector, bilinear, like the twin
    thD = ap * 1.08
    t = ((np.arange(W) + 0.5) / W * 2 - 1) * thD
    tx, ty = np.meshgrid(t, t)
    fx = tx / LAM * N * dx
    fy = ty / LAM * N * dx
    x0 = np.floor(fx).astype(int)
    y0 = np.floor(fy).astype(int)
    ax, ay = fx - x0, fy - y0
    g = lambda x, y: I[y % N, x % N]
    out = (g(x0, y0) * (1 - ax) + g(x0 + 1, y0) * ax) * (1 - ay) + (g(x0, y0 + 1) * (1 - ax) + g(x0 + 1, y0 + 1) * ax) * ay
    out[np.hypot(tx, ty) > ap] = 0
    return out.astype(np.float32)


def ronch_pc(ab, src, dC1, n=8, ap_mrad=45, phase=None, rng=None):
    # partially coherent Ronchigram: incoherent mean over n probes, each displaced by a Gaussian source
    # position (sd src, Angstrom, at the specimen) and defocused by a Gaussian energy-spread offset (sd dC1,
    # Angstrom). shifting the probe rather than the film keeps it to one phase ramp per sample. Monte Carlo
    # with n = 8 leaves some sampling noise; fine under 5 counts/px of shot noise.
    rng = np.random.default_rng(0) if rng is None else rng
    ap, dx = geometry(ap_mrad)
    if phase is None:
        phase = film(dx)
    f = np.fft.fftfreq(N, dx)
    kx, ky = np.meshgrid(f, f)
    A = np.clip((ap / LAM - np.hypot(kx, ky)) * N * dx + 0.5, 0, 1)
    I = 0
    for _ in range(n):
        x0, y0 = rng.normal(0, src, 2) if src > 0 else (0, 0)
        c = chi(kx * LAM, ky * LAM, dict(ab, C1=ab["C1"] + (rng.normal(0, dC1) / 10 if dC1 > 0 else 0)))
        probe = np.fft.ifft2(A * np.exp(-1j * c - 2j * np.pi * (kx * x0 + ky * y0)))
        I = I + np.abs(np.fft.fft2(probe * np.exp(1j * phase)))**2
    I = I / n

    thD = ap * 1.08
    t = ((np.arange(W) + 0.5) / W * 2 - 1) * thD
    tx, ty = np.meshgrid(t, t)
    fx, fy = tx / LAM * N * dx, ty / LAM * N * dx
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    ax, ay = fx - x0, fy - y0
    g = lambda x, y: I[y % N, x % N]
    out = (g(x0, y0) * (1 - ax) + g(x0 + 1, y0) * ax) * (1 - ay) + (g(x0, y0 + 1) * (1 - ax) + g(x0 + 1, y0 + 1) * ax) * ay
    out[np.hypot(tx, ty) > ap] = 0
    return out.astype(np.float32)


def phase_error(ab, ref_mrad=30):
    # the scorer's E: largest |chi| inside the 30 mrad cone in units of pi/4 (js/scenarios.js phaseError)
    r = np.arange(1, 25)[:, None] / 24 * ref_mrad * 1e-3
    p = np.arange(72)[None, :] / 72 * 2 * np.pi
    return float(np.abs(chi(r * np.cos(p), r * np.sin(p), ab)).max() / (np.pi / 4))


def score(E):
    return round(100 if E <= 1 else 100 * np.exp(-((E - 1) / 3) ** 2))


def by_term(ab, ref_mrad=30):
    # each residual alone at the cone edge, in pi/4 units (js/scenarios.js phaseByTerm)
    zero = {"C1": 0, "C3": 0, "A1": 0, "A1a": 0, "B2": 0, "B2a": 0, "A2": 0, "A2a": 0, "A3": 0, "A3a": 0}
    out = {}
    for k in ("C1", "A1", "B2", "A2", "C3", "A3"):
        one = dict(zero, **{k: ab[k]})
        if k + "a" in ab:
            one[k + "a"] = ab[k + "a"]
        out[k] = round(phase_error(one, ref_mrad), 2)
    return out
