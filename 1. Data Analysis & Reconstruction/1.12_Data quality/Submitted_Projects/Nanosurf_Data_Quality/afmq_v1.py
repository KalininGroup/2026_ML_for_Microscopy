"""First version of the score, kept only as a baseline for the comparison. Use afmq.py instead.

Q = real x tracking x clean, each 0-1.
  real      share of the contrast that is reproduced in both scan directions (surface, not noise),
            averaged over length scales 5-100 nm with equal weight per octave
  tracking  share of that which lines up after removing one constant lag. Slow or ringing feedback smears
            the two directions in opposite ways, so it lowers this term
  clean     1 - share of artifacts (line-locked interference, scars, frozen lines, feedback ringing)

sharp  tip-sharpness index in dB: noise-corrected contrast at small scales relative to large scales.
       Compare it only between scans of the same kind of surface taken with the same settings.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d

BAND = (5.0, 100.0)                     # nm, wavelengths that count towards Q
FINE, COARSE = (7.0, 14.0), (28.0, 56.0)   # nm, bands used for the sharpness index


def flatten(z):
    """Remove line offsets and a smooth quadratic bow along the fast axis."""
    z = np.asarray(z, float)
    z = z - np.median(z, 1, keepdims=True)
    x = np.linspace(-1, 1, z.shape[1])
    V = np.c_[np.ones_like(x), x, x * x]
    return z - (V @ np.linalg.lstsq(V, z.T, rcond=None)[0]).T


def _phase_model(C, k, n, max_lag=12):
    """Forward/backward phase. Returns the pure lag (scanner hysteresis) and the full smooth phase (lag + feedback)."""
    lags = np.arange(-max_lag, max_lag + 1e-9, 0.05)
    lag = lags[int(np.argmax(np.real(np.exp(-2j * np.pi * np.outer(lags, k) / n) @ C)))]
    lin = 2 * np.pi * k * lag / n
    # Local phase from neighbouring frequencies only (+-3..8 bins). Leaving the bin itself out keeps noise unbiased.
    D = C * np.exp(-1j * lin); D = D / (np.abs(D) + 1e-30) * np.sqrt(np.abs(D))
    ker = np.array([1.0] * 6 + [0] * 5 + [1.0] * 6)
    pad = np.concatenate([D[8:0:-1].conj(), D, D[-2:-10:-1].conj()])
    return lin, lin + np.angle(np.convolve(pad, ker, "valid")), lag


def spectra(a, b, size_nm, phase=None):
    """Split the fast-axis spectrum of an image pair into a shared part (signal) and the rest (noise)."""
    n = a.shape[1]; w = np.hanning(n)
    A, B = np.fft.rfft(a * w, axis=1), np.fft.rfft(b * w, axis=1)
    C = (A * B.conj()).mean(0); Pa = (np.abs(A) ** 2).mean(0); Pb = (np.abs(B) ** 2).mean(0)
    k = np.arange(len(C)); den = np.sqrt(Pa * Pb) + 1e-30
    lag = 0.0
    if phase is None:
        lin, full, lag = _phase_model(C, k, n); phase = (lin, full)
    S = np.real(C * np.exp(-1j * phase[1]))               # signed, so pure noise averages to zero
    return dict(f=k / size_nm, S=S, P=den, coh=S / den, coh_lin=np.real(C * np.exp(-1j * phase[0])) / den, lag=lag, phase=phase)


def _band_mean(f, y, band):
    """Mean over ln(f) between two wavelengths; y is averaged in 24 log-spaced bins first."""
    e = np.geomspace(1 / band[1], 1 / band[0], 25); v = []
    for lo, hi in zip(e[:-1], e[1:]):
        m = (f >= lo) & (f < hi)
        v.append(y[m].mean() if m.any() else np.interp(np.sqrt(lo * hi), f, y))
    return float(np.mean(v))


def artifacts(a, b, size_nm):
    """Shared-between-directions contrast that a surface cannot produce. Each term is a share of 0-1."""
    n = a.shape[1]; m = 0.5 * (a + b)
    # 1. line-locked interference: narrow peaks in the spectrum along the fast axis
    P = (np.abs(np.fft.rfft(m * np.hanning(n), axis=1)) ** 2).mean(0)
    lp = np.log(P + 1e-30); base = np.full_like(P, np.inf)
    for j in range(5, len(P) - 8):                         # neighbours on both sides, so a steep spectrum is not a peak
        r = min(8, j - 1); base[j] = np.exp(0.5 * (np.median(lp[j - r:j - 2]) + np.median(lp[j + 3:j + r + 1])))
    ex = np.where(P > 3 * base, P - np.where(np.isinf(base), 0, base), 0)
    tone = ex.sum() / P[2:].sum()
    # 2. scars: whole-line jumps against the neighbours, far outside the normal line-to-line scatter
    d = m - 0.5 * (np.roll(m, 1, 0) + np.roll(m, -1, 0)); r = np.sqrt((d[1:-1] ** 2).mean(1))
    med = np.median(r); mad = 1.4826 * np.median(np.abs(r - med)) + 1e-12
    bad = np.zeros(len(m), bool); bad[1:-1] = r > med + 6 * mad
    v = (m ** 2).mean(1); scar = float(1 - v[~bad].sum() / len(m) / v.mean()) if bad.any() else 0.0   # share of variance
    # 3. frozen lines: feedback not tracking, so consecutive lines are copies of each other
    s = m.std(1) + 1e-12
    cc = (m[1:] * m[:-1]).mean(1) / (s[1:] * s[:-1]); frozen = float(((cc > 0.995) | (s[1:] < 0.05 * np.median(s))).mean())
    return dict(tone=float(np.clip(tone, 0, 1)), scar=scar, frozen=frozen)


def ringing(f, S):
    """Share of shared contrast that sits in a bump. A natural rough surface has a falling spectrum, so a rise towards
    fine scales means overshooting feedback. Not valid for periodic samples such as gratings."""
    P = uniform_filter1d(np.clip(S, 0, None), 9); fine = f > 1 / 50          # ringing lives below ~50 nm here
    floor = np.minimum.accumulate(P[fine])
    return float(np.clip(np.clip(P[fine] - 1.15 * floor, 0, None).sum() / (P[2:].sum() + 1e-30), 0, 1))


def _core(a, b, size_nm, phase=None):
    s = spectra(a, b, size_nm, phase)
    s["real"] = max(0.0, _band_mean(s["f"], np.clip(s["coh"], -1, 1), BAND))
    lin = max(0.0, _band_mean(s["f"], np.clip(s["coh_lin"], -1, 1), BAND))
    s["tracking"] = min(1.0, lin / s["real"]) if s["real"] > 0.02 else 0.0
    hi, lo = (_band_mean(s["f"], s["S"] * s["f"], x) for x in (FINE, COARSE))
    s["sharp"] = 10 * np.log10(hi / lo) if hi > 0 and lo > 0 else np.nan
    return s


def score(fwd, bwd, size_nm, n_boot=0, seed=0):
    """Return Q, its parts, and (n_boot > 0) bootstrap standard errors from resampled blocks of lines."""
    a, b = flatten(fwd), flatten(bwd)
    s = _core(a, b, size_nm); art = artifacts(a, b, size_nm); art["ring"] = ringing(s["f"], s["S"])
    clean = np.prod([1 - v for v in art.values()])
    # Two real passes never agree at the finest scales. If they do, one was copied or both share a filter/noise source.
    independent = bool(np.mean(s["coh"][-len(s["coh"]) // 10:]) < 0.95)
    if not independent: clean = 0.0
    c = uniform_filter1d(s["coh"], 9); below = np.where(c[5:] < 0.5)[0]
    out = dict(Q=s["real"] * s["tracking"] * clean, real=s["real"], tracking=s["tracking"], clean=float(clean), independent=independent, sharp=s["sharp"], lag_px=s["lag"],
               res_nm=float(1 / s["f"][5 + below[0]]) if len(below) else float(2 * size_nm / a.shape[1]), **art)
    if n_boot:
        rng = np.random.default_rng(seed); L = 20; nb = a.shape[0] // L; q, t = [], []
        for _ in range(n_boot):
            i = (rng.integers(0, a.shape[0] - L, nb)[:, None] + np.arange(L)).ravel()
            r = _core(a[i], b[i], size_nm, s["phase"]); q.append(r["real"] * r["tracking"] * clean); t.append(r["sharp"])
        out.update(Q_se=float(np.std(q)), sharp_se=float(np.nanstd(t)))
    return out
