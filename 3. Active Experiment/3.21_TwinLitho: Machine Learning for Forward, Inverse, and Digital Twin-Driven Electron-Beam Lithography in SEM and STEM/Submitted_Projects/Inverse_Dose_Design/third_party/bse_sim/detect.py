"""Detectability of a buried feature: contrast, contrast-to-noise and minimum dose.

Each electron gets its own random stream, keyed by its index and the seed. Running
the background (no feature) and the feature with the same seed therefore gives
identical trajectories for every electron that never reaches the feature. The
contrast is the mean of the paired per-electron differences, so its Monte Carlo
error comes only from electrons that did reach the feature. This makes tiny
contrasts from deep features measurable with modest electron counts.

Noise model: the detector counts backscattered electrons with Poisson statistics.
With N electrons per pixel, telling a feature pixel from a background pixel at
the Rose criterion (CNR >= k, k = 5) needs N >= k^2 * eta_bg / delta_eta^2.
"""
from dataclasses import dataclass

import numpy as np

from .mc import simulate

E_CHARGE = 1.602176634e-19  # C
ROSE_K = 5.0


def window_mask(exit_E, lo, hi):
    return (exit_E > lo) & (exit_E <= hi)


@dataclass
class Detectability:
    E0: float
    eta_bg: float
    delta_eta: float        # feature minus background, all BSE (> 50 eV)
    delta_err: float        # Monte Carlo 1-sigma error of delta_eta
    n_min: float            # electrons per pixel for CNR = 5 (inf if not resolved)
    best_window: tuple      # (lo, hi) keV of the best energy filter
    n_min_filtered: float   # electrons per pixel with that filter
    significance: float     # delta_eta / delta_err
    se_bg: float = np.nan        # SE yield of the background
    se_delta: float = np.nan     # SE yield change over the feature
    se_delta_err: float = np.nan
    n_min_se: float = np.inf     # electrons per pixel for CNR = 5 with an ideal SE detector

    @property
    def se_contrast(self):
        return self.se_delta / self.se_bg

    @property
    def contrast(self):
        return self.delta_eta / self.eta_bg

    def dwell_time(self, current_nA=1.0, filtered=False):
        """Seconds per pixel at a given beam current to reach CNR = 5."""
        n = self.n_min_filtered if filtered else self.n_min
        return n * E_CHARGE / (current_nA * 1e-9)


def _rose(eta_bg, delta, k=ROSE_K):
    if delta <= 0 or eta_bg <= 0:
        return np.inf
    return k * k * eta_bg / (delta * delta)


def evaluate(background, feature, E0, n=20000, x=0.0, seed=7, min_sigma=3.0,
             windows=None, **kw):
    """Detectability of `feature` (a Sample) against `background` at energy E0 keV.

    `windows`: list of (lo, hi) BSE energy windows in units of E0 to try as
    energy filters. By default, high-pass and low-pass cuts in steps of 0.1 E0.
    """
    rb = simulate(background, E0, n=n, x=x, seed=seed, **kw)
    rf = simulate(feature, E0, n=n, x=x, seed=seed, **kw)
    bg, fe = rb.exit_E, rf.exit_E
    if windows is None:
        f = np.round(np.arange(0.0, 1.0, 0.1), 2)
        windows = [(lo, 1.0) for lo in f] + [(0.0, hi) for hi in f[1:]]

    def stats(lo, hi):
        a = window_mask(bg, lo * E0, hi * E0).astype(float)
        b = window_mask(fe, lo * E0, hi * E0).astype(float)
        d = b - a
        delta = d.mean()
        err = d.std(ddof=1) / np.sqrt(n) if d.any() else 0.0
        return a.mean(), delta, err

    eta_bg, delta, err = stats(0.05 / E0, 1.0)
    sig = abs(delta) / err if err > 0 else (np.inf if delta else 0.0)
    resolved = sig >= min_sigma
    # contrast can be negative (feature darker); detection uses |delta|
    n_min = _rose(eta_bg, abs(delta)) if resolved else np.inf

    best, n_best = (0.05 / E0, 1.0), n_min
    for lo, hi in windows:
        b, d, e = stats(max(lo, 0.05 / E0), hi)
        if e <= 0 or abs(d) / e < min_sigma:
            continue
        nm = _rose(b, abs(d))
        if nm < n_best:
            best, n_best = (float(lo * E0), float(hi * E0)), nm
    if best == (0.05 / E0, 1.0):
        best = (0.05, E0)
    # secondary electrons, paired the same way; Poisson counting of SE assumed
    dse = rf.se - rb.se
    se_bg = float(rb.se.mean())
    se_delta = float(dse.mean())
    se_err = float(dse.std(ddof=1) / np.sqrt(n)) if dse.any() else 0.0
    se_sig = abs(se_delta) / se_err if se_err > 0 else (np.inf if se_delta else 0.0)
    n_min_se = _rose(se_bg, abs(se_delta)) if se_sig >= min_sigma else np.inf
    return Detectability(E0, eta_bg, delta, err, n_min, best, n_best, sig,
                         se_bg, se_delta, se_err, n_min_se)
