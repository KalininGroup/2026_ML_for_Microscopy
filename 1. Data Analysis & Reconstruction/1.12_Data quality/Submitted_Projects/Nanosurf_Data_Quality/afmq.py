"""AFM image quality from one forward/backward scan pair. No reference image, no training. Use raw, unfiltered channels.

Three answers from one pair:
  Q            0-1. Is the image good?        Q = sqrt(corr x real) x clean x guard
  blur_nm      Is the feedback too slow?      Length over which the feedback loop blurs along the scan line
  tip_y, tip_x Is the tip losing sharpness?   dB, fine against coarse detail. Feedback blurs only along the scan line (x),
               a blunt tip blurs both ways. tip_y is measured across the lines; tip_x along them, corrected for blur_nm

Terms of Q: corr  = plain forward/backward correlation (overall height, dominated by large features)
            real  = share of contrast that repeats in both passes, equal weight per octave, 5-100 nm
            clean = 1 - artifacts that both passes share (interference, scars, frozen lines, ringing)
            guard = 0 if the data were smoothed (across the lines, or pixel-scale noise is missing)
"""
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter, uniform_filter1d

BAND = (5.0, 100.0)                        # nm, wavelengths that count towards Q
FINE, COARSE = (7.0, 14.0), (28.0, 56.0)   # nm, bands for the sharpness indices
BLUR = np.geomspace(1, 80, 200)            # nm, search range for the feedback blur length


def flatten(z):
    """Remove line offsets and a smooth quadratic bow along the fast axis."""
    z = np.asarray(z, float); z = z - np.median(z, 1, keepdims=True); x = np.linspace(-1, 1, z.shape[1]); V = np.c_[np.ones_like(x), x, x * x]
    return z - (V @ np.linalg.lstsq(V, z.T, rcond=None)[0]).T


def _band_mean(f, y, band):
    """Mean over ln(f) between two wavelengths, from 24 log-spaced bins. Parts the pixels cannot resolve are NaN."""
    e = np.geomspace(1 / band[1], 1 / band[0], 25); v = []
    for lo, hi in zip(e[:-1], e[1:]):
        m = (f >= lo) & (f < hi); v.append(y[m].mean() if m.any() else np.interp(np.sqrt(lo * hi), f, y) if hi <= f[-1] * 1.001 else np.nan)
    return np.array(v)


def _phase(C, k, n, max_lag=12):
    """Forward/backward lag (px) and the smooth phase of the shared spectrum."""
    lags = np.arange(-max_lag, max_lag + 1e-9, 0.05); lag = lags[int(np.argmax(np.real(np.exp(-2j * np.pi * np.outer(lags, k) / n) @ C)))]
    lin = 2 * np.pi * k * lag / n; D = C * np.exp(-1j * lin); D = D / (np.abs(D) + 1e-30) * np.sqrt(np.abs(D))
    ker = np.array([1.0] * 6 + [0] * 5 + [1.0] * 6)        # neighbours only (+-3..8 bins): leaving the bin out keeps noise unbiased
    return lag, lin + np.angle(np.convolve(np.concatenate([D[8:0:-1].conj(), D, D[-2:-10:-1].conj()]), ker, "valid"))


def spectra(a, b, size_nm, phase=None):
    """Shared (signed, so noise averages to zero) and total power along the fast axis."""
    n = a.shape[1]; w = np.hanning(n); A, B = np.fft.rfft(a * w, axis=1), np.fft.rfft(b * w, axis=1); C = (A * B.conj()).mean(0)
    P = np.sqrt((np.abs(A) ** 2).mean(0) * (np.abs(B) ** 2).mean(0)) + 1e-30; k = np.arange(len(C)); lag = 0.0
    if phase is None: lag, phase = _phase(C, k, n)
    S = np.real(C * np.exp(-1j * phase)); return dict(f=k / size_nm, C=C, S=S, P=P, coh=S / P, lag=lag, phase=phase, A=A, B=B)


def feedback_blur(f, C, P):
    """Blur length L (nm) of a first-order loop. Each pass lags by atan(f L) in its own direction, so the phase between them is
    2 atan(f L), plus a small constant sensor offset. Also returns the rms phase left over (rad): large means another kind of loop."""
    m = (f > 1 / 200) & (f < 1 / 8); c, q = (C / P)[m], f[m]; off = np.linspace(-2, 2, 41); best = (-np.inf,)
    O = np.exp(-2j * np.pi * np.outer(off, q))                                       # offset in nm
    for s in (1, -1):
        v = np.real((O * c) @ np.exp(-2j * s * np.arctan(np.outer(BLUR, q))).T); i, j = np.unravel_index(v.argmax(), v.shape)
        if v[i, j] > best[0]: best = (v[i, j], s, off[i], BLUR[j])
    _, s, o, L = best; t = np.convolve(np.r_[c], np.ones(9) / 9, "valid"); md = np.exp(1j * (2 * s * np.arctan(q * L) + 2 * np.pi * q * o))[4:-4]
    w = np.abs(t); return float(L), float(np.sqrt((w * np.angle(t * md.conj()) ** 2).sum() / w.sum()))


def artifacts(a, b, s):
    """Shared contrast that a surface cannot produce. Each term is a share, 0-1."""
    n = a.shape[1]; m = 0.5 * (a + b); P = (np.abs(np.fft.rfft(m * np.hanning(n), axis=1)) ** 2).mean(0)
    # 1. interference: narrow peaks in the fast-axis spectrum, against neighbours on both sides. Ramps in from 2.5x to 3.5x
    lp = np.log(P + 1e-30); base = P.copy()
    for j in range(5, len(P) - 8): r = min(8, j - 1); base[j] = np.exp(0.5 * (np.median(lp[j - r:j - 2]) + np.median(lp[j + 3:j + r + 1])))
    tone = ((P - base) * np.clip(P / base - TONE, 0, 1)).clip(0).sum() / P[2:].sum()
    # 2. scars: lines that jump against their neighbours. The calmest tenth of the lines is the yardstick, so many scars cannot hide each other
    d = np.sqrt(np.minimum(((m[1:-1] - m[:-2]) ** 2).mean(1), ((m[1:-1] - m[2:]) ** 2).mean(1))); bad = np.r_[0, np.clip(d / np.quantile(d, .1) - SCAR, 0, 1), 0]
    v = (m ** 2).mean(1); scar = (bad * np.maximum(v / v.mean(), 1)).mean()
    # 3. frozen lines: consecutive lines are copies, so the feedback is not following the surface
    q = m.std(1) + 1e-12; cc = (m[1:] * m[:-1]).mean(1) / (q[1:] * q[:-1]); frozen = ((cc > COPY) | (q[1:] < 0.05 * np.median(q))).mean()
    # 4. ringing: a natural rough surface has a falling spectrum, so a bump below 50 nm is overshoot. Not valid for gratings
    U = uniform_filter1d(np.clip(s["S"], 0, None), 9); h = s["f"] > 1 / 50; fl = np.minimum.accumulate(U[h]); ring = np.clip(U[h] - 1.15 * fl, 0, None).sum() / (U[2:].sum() + 1e-30)
    return {k: float(np.clip(x, 0, 1)) for k, x in dict(tone=tone, scar=scar, frozen=frozen, ring=ring).items()}
SCAR, TONE, COPY = 1.7, 2.5, 0.995         # limits for jumps, spectral peaks and copied lines. Honest real scans jump 1.4 at most. ml_test.py varies all limits
FLOOR, ROWS = -38.0, 0.2                   # smoothing limits: dB of noise left at the pixel scale, and noise shared by neighbouring lines


def _db(S, f):
    h, l = (np.mean(_band_mean(f, S * f, x)) for x in (FINE, COARSE)); return float(10 * np.log10(h / l)) if h > 0 and l > 0 else np.nan


def two_d(a, b, s, size_nm):
    """Direction-resolved shared power: tip_y, the double tip (strength, position) and the repeated-line share."""
    ny, nx = a.shape; px = size_nm / nx; f = s["f"]; wy = np.hanning(ny)[:, None]
    A, B = np.fft.fft(s["A"] * wy, axis=0), np.fft.fft(s["B"] * wy * np.exp(1j * s["phase"]), axis=0); D = np.real(A * B.conj()); ky = np.abs(np.fft.fftfreq(ny, px))
    t = D[:, (f > 1 / 100) & (f < 1 / 28)].mean(1)[:ny // 2]; tip_y = _db(t, ky[:ny // 2])     # fast-axis detail too coarse for the loop to blur
    # one profile repeated on every line: power of the line average that agrees between separate blocks of lines
    bd = (f > .01) & (f < .2); nb = 10; M = np.array([q.mean(0) for q in np.array_split(s["A"][:, bd], nb)]); rep = ((np.abs(M.sum(0)) ** 2 - (np.abs(M) ** 2).sum(0)) / (nb * (nb - 1))).sum() / (np.abs(s["A"][:, bd]) ** 2).mean(0).sum()
    return tip_y, *double_tip(A, B, D, f, px), float(rep)


def double_tip(A, B, D, f, px):
    """A second contact draws every feature twice, which puts fringes on the 2D spectrum. Remove the smooth spectrum of the surface and
    transform the log spectrum again (cepstrum): the fringes become one peak, 10-50 nm out. Returns log10(peak / scatter) and its position (nm)."""
    if px > 3.4: return np.nan, (np.nan, np.nan)
    ny, nf = D.shape; fx, fy = np.broadcast_to(f[None], D.shape), np.broadcast_to(np.fft.fftfreq(ny, px)[:, None], D.shape); fr = np.hypot(fx, fy); g = (fr < 1 / 7) & (fr > 1 / 60) & (fx > .01)
    l = np.log10(np.abs(A + B) ** 2 / 4 + 1e-12); N = np.maximum((np.abs(A) ** 2 + np.abs(B) ** 2) / 2 - D, 0); w = uniform_filter(np.clip(D / (D + N + 1e-12), 0, 1), 9)
    t = lambda q, q0: (lambda v: (v - v[g].mean()) / v[g].std())(np.log(q ** 2 + q0 ** 2)); u, v, o = t(fr, .01), t(fx, .02), t(fy, .02)
    V = np.stack([np.ones_like(u), u, v, o, u * u, v * v, o * o, u ** 3, v ** 3, o ** 3, u * v, u * o])[:, g]; r = np.zeros_like(l); r[g] = np.clip(l[g] - np.linalg.lstsq((V * w[g]).T, l[g] * w[g], rcond=None)[0] @ V, -1, 1) * w[g] ** 2
    h = int(round(60 / px)); R = np.fft.fftshift(np.fft.irfft(np.fft.ifft(r, axis=0), 2 * (nf - 1), axis=1)); cy, cx = ny // 2, nf - 1; h = min(h, cy, cx - 1); R = gaussian_filter(R[cy - h:cy + h, cx - h:cx + h], 1.4 / px)
    y, x = np.mgrid[-h:h, -h:h] * px; q = np.hypot(x, y); z = (q >= 10) & (q <= 50); k = np.argmax(np.where(z, R, -9)); return float(np.log10(R.flat[k] / (1.48 * np.median(np.abs(R[z]))))), (float(x.flat[k]), float(y.flat[k]))


def score(fwd, bwd, size_nm, slow_nm=None):
    """Full result for one scan pair. A partial scan (about 40 lines or more) is enough for Q and blur_nm."""
    a, b = flatten(fwd), flatten(bwd); ny, nx = a.shape; s = spectra(a, b, size_nm); f = s["f"]; warn = []
    c = np.clip(_band_mean(f, np.clip(s["coh"], -1, 1), BAND), -1, 1)
    if np.isnan(c).any(): warn.append("pixels too coarse: scales below %.0f nm are not resolved and count as zero" % (2 * size_nm / nx))
    real = max(0.0, float(np.nan_to_num(c).mean())); corr = max(0.0, max(np.corrcoef(np.roll(b, l, 1)[:, 12:-12].ravel(), a[:, 12:-12].ravel())[0, 1] for l in range(-10, 11)))
    L, fit = feedback_blur(f, s["C"], s["P"]); art = artifacts(a, b, s); clean = float(np.prod([1 - v for v in art.values()]))
    full = ny >= 150; ty, pk, at, rep = two_d(a, b, s, size_nm) if full else (np.nan, np.nan, (np.nan, np.nan), np.nan)
    # Raw data carry noise at the pixel scale, and the noise in one line knows nothing about the next. Smoothed data break one or both rules
    px = size_nm / nx; N = np.maximum(s["P"] - s["S"], 0); floor = float(10 * np.log10((N[f > 1 / (2.2 * px)].mean() + 1e-30) / (N[(f > 1 / (20 * px)) & (f < 1 / (10 * px))].mean() + 1e-30)))
    B = s["B"] * np.exp(1j * s["phase"]); w = lambda U: U / (np.sqrt((np.abs(U) ** 2).mean(0)) + 1e-30); D = (w(s["A"]) - w(B))[:, (f > 1 / (3 * px)) & (f < 1 / (2.1 * px))]
    rows = float((D[1:] * D[:-1].conj()).sum().real / ((np.abs(D) ** 2).sum() + 1e-30)); guard = 1 / (1 + np.exp(-(floor - FLOOR) / 1.0)) / (1 + np.exp((rows - ROWS) / .02))
    fine = np.isnan(_band_mean(f, s["S"], FINE)).any(); tx = np.nan if fine else _db(s["S"] * (1 + (f * L) ** 2), f)
    if np.mean(s["coh"][-len(f) // 10:]) > 0.95: warn.append("passes agree at pixel scale: one may be a copy or filtered"); clean = 0.0
    if rows > .15: warn.append("noise repeats from line to line: data look smoothed across the lines")
    if floor < -36: warn.append("pixel-scale noise is missing: data look smoothed along the lines")
    if art["scar"] > .02: warn.append("damaged lines")
    if art["tone"] > .05: warn.append("interference")
    if pk > PEAK and art["scar"] < .02: warn.append("possible double tip, second contact about %.0f nm away" % np.hypot(*at))      # damaged lines can also make a peak
    if rep > .05: warn.append("same profile on every line: rotate the sample and rescan")
    u = uniform_filter1d(s["coh"], 9); below = np.where(u[5:] < 0.5)[0]
    return dict(Q=float(np.sqrt(corr * real) * clean * guard), corr=float(corr), real=real, clean=clean, guard=float(guard), blur_nm=L, loop_misfit=fit, tip_y=ty, tip_x=tx, sharp_raw=np.nan if fine else _db(s["S"], f),
                res_nm=float(1 / f[5 + below[0]]) if len(below) else 2 * size_nm / nx, lag_px=float(s["lag"]), noise_floor=floor, line_noise_corr=rows, double_tip=pk, double_at=at, repeat=rep, **art, warnings=warn)
PEAK = 0.65                                # untouched real scans reach 0.60
