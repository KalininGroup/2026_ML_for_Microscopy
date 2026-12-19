"""Simple, documented features of a cascade map M (n_energy, n_nu) with energy axis E and filling axis nu.

These are starting points, not the answer: the ridge, the pinned windows (where the spectral peak sits at E_F)
and the resets (where the peak jumps away from E_F).
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def ridge(M, E, emax=60.0, smooth=1.0):
    """Energy of the strongest peak within |E| <= emax for every filling column (after Gaussian smoothing in meV)."""
    sel = np.abs(E) <= emax
    Ms = gaussian_filter1d(np.asarray(M, float)[sel], max(smooth / (E[1] - E[0]), 1e-3), axis=0)
    return E[sel][np.argmax(Ms, axis=0)]


def pinned(M, E, tol=4.0, emax=60.0):
    """Boolean per filling column: the ridge lies within tol meV of E_F (the peak is 'pinned')."""
    return np.abs(ridge(M, E, emax)) <= tol


def windows(mask, nu):
    """Contiguous intervals [(nu_start, nu_end), ...] where mask is True."""
    out, start = [], None
    for m, n in zip(mask, nu):
        if m and start is None:
            start = n
        if not m and start is not None:
            out.append((start, prev)); start = None
        prev = n
    if start is not None:
        out.append((start, prev))
    return out


def resets(M, E, nu, jump=8.0, emax=60.0):
    """Fillings where the ridge energy jumps by more than `jump` meV between neighbouring columns."""
    r = ridge(M, E, emax)
    d = np.abs(np.diff(r))
    return [0.5 * (nu[i] + nu[i + 1]) for i in np.where(d > jump)[0]]
