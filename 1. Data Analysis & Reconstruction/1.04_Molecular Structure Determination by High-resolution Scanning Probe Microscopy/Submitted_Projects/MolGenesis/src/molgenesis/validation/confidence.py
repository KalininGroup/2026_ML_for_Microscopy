"""How sure can we be that candidate A, rather than candidate B, explains an image?

compare() ranks candidates by chi2_red but, as its docstring says, pixels are not
independent, so a chi2 difference overstates how decisive the ranking is. This
module turns two Match results into a probability that holds up under correlated
noise (scan-line noise, filtering), and reports the white-noise figure beside it.

The statistic is T = sum(residual_B^2 - residual_A^2) over the scored pixels.
Write d = fitted_A - fitted_B (the two best-fit images differ only where the
candidates differ). If A is true, T = sum(d^2) + 2 sum(noise * d); if B is true
the sign of the first term flips. So T is Gaussian with mean +D or -D, D = sum(d^2),
and variance V = 4 d' C d, where C is the noise covariance. The log-odds for A is
2 D T / V. With white noise V = 4 sigma^2 D and this reduces to T / (2 sigma^2),
the textbook likelihood ratio. With correlated noise V is larger and the honest
confidence is lower. d' C d is estimated as sum_k |FFT(d)|^2 S(k) / n, with the
noise power spectrum S taken from the periodogram of the better-fitting residual.

Equal prior odds are assumed. Both candidates must have been compared with the
same exp and mask.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class Confidence:
    p_a: float              # probability that A, not B, is the better explanation (correlation-aware)
    p_a_white: float        # same, assuming independent pixels with the given sigma
    log_odds: float
    log_odds_white: float
    inflation: float        # V / V_white: how many times the white-noise variance understates the truth
    separation: float       # D / sqrt(V): distance between the two hypotheses in standard deviations (x2)


def _sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -700, 700))))


def confidence(match_a, match_b, noise_sigma, mask=None, smooth=0.0):
    """Probability that match_a's candidate, rather than match_b's, produced the image.

    match_a, match_b: Match objects from compare() on the same exp (and mask).
    noise_sigma: the per-pixel noise used in compare(); only the white-noise figure depends on it.
    smooth: optional Gaussian width (frequency pixels) for the noise power spectrum. Leave at 0 when
        scan-line noise may be present: its power sits on one line of the spectrum and smoothing dilutes it.
    """
    ra, rb = np.asarray(match_a.residual, float), np.asarray(match_b.residual, float)
    if ra.shape != rb.shape:
        raise ValueError("matches come from different images")
    m = np.ones(ra.shape, bool) if mask is None else np.asarray(mask, bool)
    d = np.where(m, rb - ra, 0.0)            # fitted_A - fitted_B = (exp - ra) - (exp - rb)
    D = float(np.sum(d ** 2))
    if D == 0:
        return Confidence(0.5, 0.5, 0.0, 0.0, 1.0, 0.0)
    T = float(np.sum(np.where(m, rb ** 2 - ra ** 2, 0.0)))

    best = ra if match_a.chi2_red <= match_b.chi2_red else rb
    noise = np.where(m, best - best[m].mean(), 0.0)
    n = int(m.sum())
    power = np.abs(np.fft.fft2(noise)) ** 2 / n                      # periodogram, E = S(k)
    if smooth > 0:
        power = ndimage.gaussian_filter(power, smooth, mode="wrap")
    dCd = float(np.sum(np.abs(np.fft.fft2(d)) ** 2 * power) / d.size)
    V = 4.0 * dCd
    V_white = 4.0 * noise_sigma ** 2 * D
    lo, lo_w = 2.0 * D * T / V, 2.0 * D * T / V_white
    return Confidence(_sigmoid(lo), _sigmoid(lo_w), lo, lo_w, V / V_white, D / np.sqrt(V))


def surrogate_noise(residual, rng):
    """Random field with exactly the power spectrum of residual (phase randomisation).

    Keeps every correlation in the noise, including scan-line offsets, whose power
    sits on a single line of the spectrum and would be smeared by any smoothing.
    """
    r = np.asarray(residual, float)
    amplitude = np.abs(np.fft.fft2(r - r.mean()))
    white = np.fft.fft2(rng.normal(0, 1, r.shape))                  # Hermitian-symmetric random phases
    return np.real(np.fft.ifft2(amplitude * white / (np.abs(white) + 1e-300)))
