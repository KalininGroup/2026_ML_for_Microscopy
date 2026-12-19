"""Correctness checks.  Run:  python -m pytest -q tests   (or  python tests/test_core.py)"""
import itertools, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from isingdesc.simulate import kawasaki_mc, energy
from isingdesc.render import render_stm
from isingdesc.lattice import image_to_lattice
from isingdesc.codebooks import (physics_nn_codebook, expert_nnn_codebook, orbit_bins, matrix_to_perm,
                                 d4_matrices, NN, NNN, pattern_codes)
from isingdesc.discovery import AutoCodebook
from isingdesc.inference import statistical_distance, fit_params


def _notebook_canonical(p):
    """The notebook's canonical_config, applied to our integer pattern encoding."""
    def transforms_4(v):
        rots = [v[i:] + v[:i] for i in range(4)]
        refl = (v[0], v[3], v[2], v[1])
        return rots + [refl[i:] + refl[:i] for i in range(4)]
    nbs = tuple((p >> k) & 1 for k in range(1, 5))
    return (p & 1, min(transforms_4(nbs)))


def test_physics_codebook_equals_notebook_partition():
    cb = physics_nn_codebook()
    assert cb.n_bins == 12
    pairs = {(int(cb.bins[p]), _notebook_canonical(p)) for p in range(32)}
    assert len(pairs) == 12           # bijection between our bins and the notebook's configurations


def test_burnside_counts():
    assert expert_nnn_codebook().n_bins == 102
    d2 = [M for M in d4_matrices() if abs(M[0, 1]) == 0]          # {1, m_x, m_y, C2}
    assert len(d2) == 4
    assert orbit_bins(4, [matrix_to_perm(M, NN) for M in d2]).max() + 1 == 18


def test_mc_conserves_composition_and_lowers_energy():
    s, samples = kawasaki_mc(n=32, w0=0.8, sweeps=200, burn=50, sample_every=50, seed=3)
    assert abs(s.mean() - 0.45) < 1e-3
    r = np.random.default_rng(0).permutation(s.ravel()).reshape(s.shape)
    assert energy(s, 0.8) < 0.8 * energy(r, 0.8)                   # ordered vs random


def test_mc_matches_exact_enumeration_small_lattice():
    """4x4 periodic lattice, 8 Se atoms: compare <unlike NN pairs> with exact enumeration."""
    n, w0 = 4, 0.6
    E = []
    for idx in itertools.combinations(range(16), 8):
        s = np.zeros(16, np.int8); s[list(idx)] = 1
        E.append(energy(s.reshape(4, 4), 1.0))
    E = np.array(E); wts = np.exp(-w0 * E)
    exact = (E * wts).sum() / wts.sum()
    _, samples = kawasaki_mc(n=n, x_se=0.5, w0=w0, sweeps=60000, burn=1000, sample_every=7, seed=1)
    mc = np.mean([energy(x, 1.0) for x in samples])
    assert abs(mc - exact) < 0.1, (mc, exact)


def test_lattice_detection_exact_at_notebook_noise():
    s, _ = kawasaki_mc(w0=0.55, seed=5)
    img = render_stm(s, noise=0.12, rng=np.random.default_rng(1))
    lab, info = image_to_lattice(img)
    assert lab.shape == s.shape and info['n_species'] == 2
    assert (lab == s).mean() > 0.995


def test_discovery_recovers_physics_codebook_for_nn_model():
    s, _ = kawasaki_mc(w0=0.5, seed=11)
    cb = AutoCodebook().fit(s)
    assert sorted(cb.offsets) == sorted(NN) and cb.n_bins == 12


def test_discovery_finds_nnn_and_anisotropy():
    s, _ = kawasaki_mc(w0=0.4, w1=0.3, seed=12)
    assert sorted(AutoCodebook().fit(s).offsets) == sorted(NN + NNN)
    s, _ = kawasaki_mc(w0=0.3, dwx=0.6, seed=13)
    assert AutoCodebook().fit(s).n_bins == 18


def test_statistical_distance_and_fit():
    p = np.array([0.2, 0.3, 0.5])
    assert statistical_distance(p, p) < 1e-6
    assert abs(statistical_distance([1, 0], [0, 1]) - np.pi / 2) < 1e-12
    grid = np.linspace(0, 1, 11)[:, None]
    hists = [np.array([1 - 0.5 * g, 0.5 * g]) + 0.1 for g in grid[:, 0]]
    est, _ = fit_params(np.array([1 - 0.5 * 0.43, 0.5 * 0.43]) + 0.1, hists, grid)
    assert abs(est[0] - 0.43) < 0.02


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('ok', name)
