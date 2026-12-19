"""Scan reversal estimator from Team Eureka 3.1. See PROVENANCE.md."""
import math
import numpy as np

def _detrend(x):
    t = np.arange(x.size, dtype=float)
    t -= t.mean()
    d = float(np.dot(t, t))
    slope = float(np.dot(t, x - x.mean())) / d if d > 0 else 0.0
    return x - x.mean() - slope * t


def srs_lag(h_tr, h_rt, smooth=3, lo_frac=0.25):
    """Scan-reversal spectroscopy. Trace and retrace are the same surface H(k) seen through the closed loop
    T and its time-reverse conj(T):  Y_T = H T,  Y_R = H conj(T),  so  Y_T conj(Y_R) = |H|^2 T^2  and the
    cross-phase is 2 x the closed-loop phase at each spatial frequency k (rad/pixel), independent of H.
    A pure lag L gives cross-phase -2 k L. Returns (L in pixels from the coherence-weighted phase slope over
    the lowest lo_frac of the band, the weighted coherence). Bins are smoothed over `smooth` neighbours so
    that the coherence means something on a single line."""
    a, b = _detrend(np.asarray(h_tr, float)), _detrend(np.asarray(h_rt, float))
    n = a.size
    if n < 16:
        return float("nan"), 0.0
    w = np.hanning(n)
    A, B = np.fft.rfft(a * w), np.fft.rfft(b * w)
    ker = np.ones(smooth) / smooth
    S = np.convolve(A * np.conj(B), ker, "same")
    Pa = np.convolve(np.abs(A) ** 2, ker, "same")
    Pb = np.convolve(np.abs(B) ** 2, ker, "same")
    coh = np.abs(S) ** 2 / np.maximum(Pa * Pb, 1e-300)
    j = np.arange(S.size)
    k = 2.0 * np.pi * j / n
    psi = np.angle(S)

    def fit(jlo, jhi, d0):
        sel = (j >= jlo) & (j <= jhi)
        if sel.sum() < 2:
            return float("nan"), 0.0
        r = np.angle(np.exp(1j * (psi[sel] + 2.0 * k[sel] * d0)))      # unwrap around the coarse lag
        wt = np.abs(S[sel]) * coh[sel]
        sw = float(wt.sum())
        if not sw > 0:
            return float("nan"), 0.0
        d = d0 - float(np.sum(wt * k[sel] * r)) / (2.0 * float(np.sum(wt * k[sel] ** 2)))
        return d, float(np.sum(wt * coh[sel]) / sw)

    jn = S.size - 1
    d0, _ = fit(1, 3, 0.0)
    d0 = d0 if math.isfinite(d0) else 0.0
    jhi = max(3, int(lo_frac * jn))
    if d0 > 0:
        jhi = min(jhi, max(3, int(n / (8.0 * d0))))          # keep 2 k L < pi / 2 (no wrapping)
    return fit(1, jhi, d0)

