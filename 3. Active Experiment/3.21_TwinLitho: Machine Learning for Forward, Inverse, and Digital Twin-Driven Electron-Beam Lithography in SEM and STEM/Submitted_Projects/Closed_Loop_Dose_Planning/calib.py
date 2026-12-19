"""Twin calibration from measurements: fit (dx, dy, gain, core) so the twin reproduces the developed patterns
observed after each exposure. Uses only data the closed loop already has (dose applied, developed pattern seen).
Exhaustive search over a grid, so it is deterministic and cannot get stuck in a local minimum."""
import numpy as np
from scipy.ndimage import convolve1d
from twinlitho import gaussian, shift

DX = range(-8, 9); DY = range(-8, 9)
CORES = np.arange(0.90, 2.51, 0.05)
GAINS = np.arange(0.60, 1.21, 0.01)


def _blur(a, k):
    return convolve1d(convolve1d(a, k, axis=0, mode='constant'), k, axis=1, mode='constant')


def fit_belief(doses, observed, base, prior=None, prior_weight=0.5):
    """doses/observed: lists of (80x80 float dose, 80x80 bool developed). base: Process with pitch/halo/fraction.
    Returns (belief_process, mismatch_px_per_exposure_at_best)."""
    f = base.fraction
    halo_k = gaussian(base.halo / base.pitch)
    halos = [_blur(d, halo_k) for d in doses]
    inv_g = 1.0 / GAINS
    best = (1e18, None)
    for core in CORES:
        ck = gaussian(core / base.pitch)
        bl = [(1 - f) * _blur(d, ck) + f * h for d, h in zip(doses, halos)]
        for dx in DX:
            for dy in DY:
                mis = np.zeros(len(GAINS))
                for b, o in zip(bl, observed):
                    s = shift(b, dx, dy)
                    st = np.sort(s[o]); sf = np.sort(s[~o])
                    # obs True but g*s < 1  -> s < 1/g ; obs False but g*s >= 1 -> s >= 1/g
                    mis += np.searchsorted(st, inv_g, side='left') + (len(sf) - np.searchsorted(sf, inv_g, side='left'))
                if prior is not None:
                    mis = mis + prior_weight * (abs(dx - prior.dx) + abs(dy - prior.dy)
                                                + 10 * abs(core - prior.core) + 10 * abs(GAINS - prior.gain))
                i = int(np.argmin(mis))
                if mis[i] < best[0]:
                    best = (float(mis[i]), (dx, dy, float(GAINS[i]), float(core)))
    dx, dy, g, c = best[1]
    from dataclasses import replace
    return replace(base, dx=dx, dy=dy, gain=g, core=c), best[0]
