"""Fixed-composition (Kawasaki-type) Monte Carlo for a binary lattice gas.

Hamiltonian (energies in units of k_B T):

    E = w0  * #(unlike nearest-neighbour pairs, both axes)            [notebook model]
      + w1  * #(unlike next-nearest-neighbour (diagonal) pairs)       [extension]
      + dwx * #(unlike NN pairs along x only)                          [anisotropy extension]

With w1 = dwx = 0 this is exactly the model of 13_00_Knowledge_Extraction_FeSeTe.ipynb.
Multi-species: pass x_se as a list of K fractions (labels 0..K-1).  "Unlike" then means
"different species" (a K-state Potts lattice gas); the Monte Carlo code is unchanged.
Moves swap two randomly chosen sites of opposite species anywhere on the lattice
(non-local Kawasaki), accepted with the Metropolis rule min(1, exp(-dE)).

The loop is compiled with numba: ~100x faster than the notebook's pure-Python loop,
which is what makes large simulation libraries and multi-seed benchmarks feasible.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _site_energy(s, r, c, n, w0x, w0y, w1):
    """Energy of all bonds touching site (r, c)."""
    v = s[r, c]
    rm, rp = (r - 1) % n, (r + 1) % n
    cm, cp = (c - 1) % n, (c + 1) % n
    e = 0.0
    e += w0y * ((v != s[rm, c]) + (v != s[rp, c]))
    e += w0x * ((v != s[r, cm]) + (v != s[r, cp]))
    if w1 != 0.0:
        e += w1 * ((v != s[rm, cm]) + (v != s[rm, cp]) + (v != s[rp, cm]) + (v != s[rp, cp]))
    return e


@njit(cache=True)
def _kawasaki(s, w0x, w0y, w1, sweeps, burn, sample_every, out, seed):
    np.random.seed(seed)
    n = s.shape[0]
    n_moves = n * n
    k = 0
    for sweep in range(sweeps):
        for _ in range(n_moves):
            r1 = np.random.randint(n); c1 = np.random.randint(n)
            r2 = np.random.randint(n); c2 = np.random.randint(n)
            if s[r1, c1] == s[r2, c2]:
                continue
            before = _site_energy(s, r1, c1, n, w0x, w0y, w1) + _site_energy(s, r2, c2, n, w0x, w0y, w1)
            t = s[r1, c1]; s[r1, c1] = s[r2, c2]; s[r2, c2] = t
            after = _site_energy(s, r1, c1, n, w0x, w0y, w1) + _site_energy(s, r2, c2, n, w0x, w0y, w1)
            dE = after - before
            # A bond shared by the two swapped sites is unlike both before and after,
            # so the double counting cancels in dE (same argument as in the notebook).
            if dE > 0.0 and np.random.random() > np.exp(-dE):
                t = s[r1, c1]; s[r1, c1] = s[r2, c2]; s[r2, c2] = t
        if sweep >= burn and (sweep - burn) % sample_every == 0 and k < out.shape[0]:
            out[k] = s
            k += 1
    return k


def random_lattice(n, x_se, rng):
    flat = np.zeros(n * n, dtype=np.int8)
    if np.ndim(x_se):                                  # K species with fractions x_se[0..K-1]
        edges = np.round(np.cumsum(x_se) / np.sum(x_se) * n * n).astype(int)
        start = 0
        for k, e in enumerate(edges):
            flat[start:e] = k
            start = e
        rng.shuffle(flat)
        return flat.reshape(n, n)
    flat[:int(round(x_se * n * n))] = 1
    rng.shuffle(flat)
    return flat.reshape(n, n)


def kawasaki_mc(n=48, x_se=0.45, w0=0.55, w1=0.0, dwx=0.0, sweeps=450, burn=150,
                sample_every=30, seed=0):
    """Return (final_lattice, list_of_samples). 1 = Se (bright), 0 = Te (dark)."""
    rng = np.random.default_rng(seed)
    s = random_lattice(n, x_se, rng)
    n_samp = max(0, (sweeps - burn - 1) // sample_every + 1)
    out = np.zeros((max(n_samp, 1), n, n), dtype=np.int8)
    k = _kawasaki(s, float(w0 + dwx), float(w0), float(w1), sweeps, burn, sample_every, out,
                  int(rng.integers(2**31 - 1)))
    return s, [out[i].copy() for i in range(k)]


def energy(s, w0=0.55, w1=0.0, dwx=0.0):
    """Total energy (k_B T units) with periodic boundaries."""
    ux = (s != np.roll(s, 1, 1)).sum()
    uy = (s != np.roll(s, 1, 0)).sum()
    e = (w0 + dwx) * ux + w0 * uy
    if w1:
        d1 = (s != np.roll(np.roll(s, 1, 0), 1, 1)).sum()
        d2 = (s != np.roll(np.roll(s, 1, 0), -1, 1)).sum()
        e += w1 * (d1 + d2)
    return float(e)
