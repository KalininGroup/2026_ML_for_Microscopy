"""TrustField: reliability-aware off-axis electron holography (synthetic study).
Author: Hammam Abu Saleh."""
import numpy as np
from scipy.ndimage import gaussian_filter

N = 128
Y, X = np.mgrid[0:N, 0:N].astype(float)
FY, FX = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing="ij")
CARRIER = (0.21875, 0.15625)      # (fx, fy), cycles/pixel
RADIUS = 0.085                    # sideband aperture, fixed for every method
NMAX = 16                         # max object/reference frame pairs
TOL = 0.12                        # accepted scene phase RMSE (rad)
FAULTS = ["nominal", "low_dose", "low_visibility", "phase_jump", "stale_reference"]

def aperture(dfx, dfy):
    return 1.0 / (1.0 + (np.hypot(dfx, dfy) / RADIUS) ** 8)

def smooth(rng, s, amp):
    a = gaussian_filter(rng.standard_normal((N, N)), s, mode="wrap")
    return amp * a / (a.std() + 1e-12)

def make_scene(seed, fault=None, shift=False):
    """Known phase/amplitude plus acquisition conditions. shift=True is an unseen domain."""
    rng = np.random.default_rng(seed)
    if fault is None:
        fault = rng.choice(FAULTS, p=[.45, .2, .12, .15, .08])
    phase = smooth(rng, 14, rng.uniform(.2, .6))
    amp = np.ones((N, N))
    for _ in range(rng.integers(2, 6) + (3 if shift else 0)):
        cx, cy = rng.uniform(20, 108, 2)
        r = rng.uniform(5, 12) if shift else rng.uniform(9, 22)
        d = np.hypot(X - cx, Y - cy)
        m = .5 * (1 - np.tanh((d - r) / 2))
        phase += rng.uniform(-1.3, 1.3) * np.sqrt(np.clip(1 - (d / (r + 2)) ** 2, 0, 1))
        amp *= 1 - rng.uniform(.05, .25) * m
    dose, vis = rng.uniform(30, 150), rng.uniform(.18, .4)     # counts/pixel/frame
    if fault == "low_dose": dose = rng.uniform(3, 14)
    if fault == "low_visibility": vis = rng.uniform(.025, .08)
    if shift: dose *= .7
    inst = smooth(rng, 24, .3)          # instrument distortion shared with reference
    return dict(phase=phase, amp=amp, dose=dose, vis=vis, inst=inst, fault=str(fault), seed=seed)

def acquire(sc):
    """NMAX object and reference holograms: Poisson + read noise, random fringe drift."""
    rng = np.random.default_rng(sc["seed"] + 10_000_019)
    carrier = 2 * np.pi * (CARRIER[0] * X + CARRIER[1] * Y)
    jump_at = rng.integers(1, 4)
    bump = smooth(rng, 12, rng.uniform(.5, 1.0))
    ref_err = smooth(rng, 20, rng.uniform(.2, .45)) if sc["fault"] == "stale_reference" else 0
    def holo(amp, ph):
        ph = ph + carrier + rng.uniform(-np.pi, np.pi)
        mean = sc["dose"] * (1 + amp**2 + 2 * sc["vis"] * amp * np.cos(ph)) / 2
        return rng.poisson(np.clip(mean, 0, None)) + rng.normal(0, 1.0, (N, N))
    obj, ref = [], []
    for k in range(NMAX):
        extra = bump if (sc["fault"] == "phase_jump" and k >= jump_at) else 0   # charging
        obj.append(holo(sc["amp"], sc["phase"] + sc["inst"] + extra))
        ref.append(holo(np.ones((N, N)), sc["inst"] + ref_err))
    return np.array(obj), np.array(ref)

def find_carrier(h):
    F = np.abs(np.fft.fft2(h - h.mean()))
    F[(np.hypot(FX, FY) < 2.0 * RADIUS) | (FX <= 0)] = 0
    i = np.unravel_index(np.argmax(F), F.shape)
    return FX[i], FY[i]

def sideband(h, fc):
    """Complex image wave of each frame, and its noise variance from empty Fourier space."""
    h = np.atleast_3d(h.T).T
    h = h - h.mean(axis=(1, 2), keepdims=True)
    F = np.fft.fft2(h * np.exp(-2j * np.pi * (fc[0] * X + fc[1] * Y)))
    W = aperture(FX, FY)
    g = np.hypot(((FX + fc[0] + .5) % 1) - .5, ((FY + fc[1] + .5) % 1) - .5)
    empty = (g > .2) & (np.hypot(FX, FY) > .2) & (np.hypot(((FX + 2*fc[0] + .5) % 1) - .5,
                                                 ((FY + 2*fc[1] + .5) % 1) - .5) > .2)
    pw = np.median(np.abs(F[:, empty])**2, axis=1) / np.log(2)
    var = pw * np.sum(W**2) / N**4
    return np.fft.ifft2(F * W), var

def align(c):
    """Remove per-frame fringe drift (global phase piston)."""
    t = c[0]
    for _ in range(3):
        p = np.angle(np.sum(c * np.conj(t), axis=(1, 2)))
        a = c * np.exp(-1j * p)[:, None, None]
        t = a.mean(0)
    return a

def reconstruct(co, vo, cr, vr, n):
    """Coherent average of n pairs. Returns wave, per-pixel sigma, inconsistency score."""
    parts, chis = [], []
    for c, v in ((co[:n], vo[:n]), (cr[:n], vr[:n])):
        a = align(c); m = a.mean(0)
        noise = v.mean()
        s2 = (noise / n / 2) / (np.abs(m)**2 + noise / n)        # shot-noise phase variance
        parts.append((m, s2))
        if n > 1:   # frame-to-frame phase scatter relative to the noise-only expectation
            d = np.angle(a * np.conj(m))
            d = np.array([gaussian_filter(x, 5) for x in d])
            e = np.array([gaussian_filter(np.random.default_rng(j).standard_normal((N, N)), 5).std()
                          for j in range(3)]).mean()
            ew = e * np.sqrt(np.median(noise / 2 / (np.abs(m)**2 + 1e-9)))
            chis.append(np.sqrt((d**2).mean()) / (ew + .01))
    wave = parts[0][0] * np.conj(parts[1][0])
    sigma = np.sqrt(parts[0][1] + parts[1][1])
    return wave, sigma, (max(chis) if chis else np.nan)

def truth_phase(sc):
    """Truth at the SAME spatial resolution as every reconstruction."""
    w = sc["amp"] * np.exp(1j * sc["phase"])
    return np.angle(np.fft.ifft2(np.fft.fft2(w) * aperture(FX, FY)))

def phase_error(wave, truth):
    d = wave * np.exp(-1j * truth)
    d = d * np.exp(-1j * np.angle(np.sum(d / (np.abs(d) + 1e-12))))
    return np.angle(d)

def gradient_error(wave, truth):
    w = wave / (np.abs(wave) + 1e-12); t = np.exp(1j * truth)
    e = [np.angle(np.roll(w, -1, a) * np.conj(w)) - np.angle(np.roll(t, -1, a) * np.conj(t)) for a in (0, 1)]
    return float(np.sqrt(np.mean(np.angle(np.exp(1j * np.array(e)))**2)))

def process(sc):
    obj, ref = acquire(sc)
    fc = find_carrier(ref[0])
    co, vo = sideband(obj, fc); cr, vr = sideband(ref, fc)
    return co, vo, cr, vr

def evaluate_scene(sc, levels=(1, 2, 4, 8, 16)):
    data, t, out = process(sc), truth_phase(sc), {}
    for n in levels:
        wave, sig, chi = reconstruct(*data, n)
        e = phase_error(wave, t)
        out[n] = dict(rmse=float(np.sqrt(np.mean(e**2))), grad=gradient_error(wave, t),
                      pred=float(np.sqrt(np.mean(np.minimum(sig, 1.8)**2))), chi=float(chi),
                      ratio=(np.abs(e) / (sig + 1e-9))[::4, ::4].ravel())
    return dict(fault=sc["fault"], seed=sc["seed"], n=out)
