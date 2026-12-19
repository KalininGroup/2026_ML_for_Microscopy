"""Uniform wrappers: every method turns a target sample + a Library into a parameter estimate.

    physics12_true  notebook physics codebook on the TRUE lattice (upper bound; not image-based)
    physics12_img   same codebook on the lattice detected from the image
    expert102_img   hand-designed NN+NNN D4 codebook (physics extended by an expert)
    kmeans12_img    notebook k-means window codebook learned on the target image
    auto_img        ours: Markov-blanket + discovered-symmetry codebook learned on the target
    nn_direct       neural soft codebook, parameters read directly from the network head
    nn_codebook     neural soft-codebook histogram + statistical-distance fit (like the others)
    auto_pool_img   ours + pooled-shell test (weak couplings), histogram fit
    auto_suff_img   ours + pooled shells + sufficient statistics (unlike-pair fraction per
                    discovered shell, Gaussian likelihood fit)
    ce_cv_img       cluster expansion: pair + triplet correlations, clusters chosen by CV
    pl_img          pseudo-likelihood l1 ("inverse Ising"): couplings by logistic regression,
                    no simulation library
    auto_ms_img     ours + model selection: parameters whose interaction the discovery did not
                    find are fixed to 0 (w1 = 0 if no diagonal offset is in the blanket;
                    dwx = 0 if the x<->y swap is in the accepted symmetry group)
"""
import numpy as np

from .codebooks import physics_nn_codebook, expert_nnn_codebook
from .discovery import AutoCodebook
from .kmeans_baseline import KMeansCodebook
from .inference import fit_params, block_uncertainty
from . import estimators as est_

COLORS = {  # fixed categorical slot order, validated default palette
    'auto_img': '#257de0', 'physics12_true': '#f47230', 'physics12_img': '#00b894',
    'kmeans12_img': '#f2a600', 'expert102_img': '#ee7fac', 'auto_ms_img': '#008a17', 'nn_direct': '#6a4ce2', 'nn_codebook': '#ec4647',
          'auto_pool_img': '#7fb3f0', 'auto_suff_img': '#0b3d91', 'ce_cv_img': '#8c564b', 'pl_img': '#191919'}
MARKERS = {'auto_img': 'o', 'physics12_true': 's', 'physics12_img': 'D', 'kmeans12_img': 'v',
           'expert102_img': '^', 'auto_ms_img': 'P',
           'nn_direct': 'X', 'nn_codebook': 'p', 'auto_pool_img': 'h', 'auto_suff_img': 'H',
           'ce_cv_img': '<', 'pl_img': '>'}   # secondary encoding (colour-vision safe)
LABELS = {'auto_img': 'auto codebook (ours, image)', 'physics12_true': 'physics-12 (true lattice)',
          'physics12_img': 'physics-12 (image)', 'kmeans12_img': 'k-means-12 (image)',
          'expert102_img': 'expert NN+NNN (image)', 'auto_ms_img': 'auto + model selection (ours)',
          'nn_direct': 'neural net, direct regression', 'nn_codebook': 'neural soft codebook + fit',
          'auto_pool_img': 'auto + pooled shells (ours)', 'auto_suff_img': 'auto + sufficient stats (ours)',
          'ce_cv_img': 'cluster expansion + CV', 'pl_img': 'pseudo-likelihood l1 (inverse Ising)'}


KMEANS_LIB_SAMPLES = 6   # k-means must re-assign every library image per target; cap for cost


class _Cache:
    def __init__(self):
        self.d = {}

    def get(self, key, fn):
        if key not in self.d:
            self.d[key] = fn()
        return self.d[key]


def _absent_params(cb, ac, lib):
    """Parameters whose interaction the discovery did not find: w1 if no diagonal offset is in the
    blanket, dwx if the x<->y symmetry was accepted.  Returns (absent, keep, library-row mask)."""
    has_diag = any(abs(a) == 1 and abs(b) == 1 for a, b in cb.offsets)
    xy_sym = any(M[0, 1] != 0 for M in ac.group_)
    absent = [j for j, n in enumerate(lib.names)
              if (n == 'w1' and not has_diag) or (n == 'dwx' and xy_sym)]
    keep = [j for j in range(len(lib.names)) if j not in absent]
    rows = np.all(np.isclose(lib.grid[:, absent], 0.0), axis=1) if absent else np.ones(len(lib.grid), bool)
    return absent, keep, rows


def run_method(name, target, lib, cache, blocks=False):
    """Return (estimate array, info dict)."""
    info = {}
    K = getattr(lib, 'K', 2)
    if name in ('physics12_true', 'physics12_img', 'expert102_img'):
        cb = expert_nnn_codebook(K) if name == 'expert102_img' else physics_nn_codebook(K)
        src = 'true' if name == 'physics12_true' else 'det'
        th = cb.histogram(target[src])
        lh = cache.get((id(lib), name), lambda: lib.histograms(cb.histogram, src))
        info['n_bins'] = cb.n_bins
    elif name in ('auto_img', 'auto_ms_img', 'auto_pool_img'):
        ac = AutoCodebook(pool_shells=(name == 'auto_pool_img'))
        cb = ac.fit(target['det'], K=K)
        key = (id(lib), 'auto', tuple(cb.offsets), tuple(cb.bins))
        th = cb.histogram(target['det'])
        lh = cache.get(key, lambda: lib.histograms(cb.histogram, 'det'))
        info.update(n_bins=cb.n_bins, n_offsets=len(cb.offsets), group=len(ac.group_),
                    offsets=[list(o) for o in cb.offsets])
    elif name == 'auto_suff_img':
        ac = AutoCodebook(pool_shells=True)
        cb = ac.fit(target['det'], K=K)
        orbits = ac.orbits()
        fn = lambda L: est_.pair_features(L, orbits)
        F = cache.get((id(lib), 'suff', tuple(map(tuple, orbits))), lambda: est_.library_features(lib, fn))
        # model selection: an interaction whose shell was not discovered is fixed to 0, otherwise
        # it is not identifiable from the remaining sufficient statistics (w0/w1 ridge)
        absent, keep, rows = _absent_params(cb, ac, lib)
        sub, _ = est_.fit_features(fn(target['det']), F[rows], lib.grid[rows][:, keep])
        e = np.zeros(len(lib.names)); e[keep] = sub
        info['fixed_to_zero'] = [lib.names[j] for j in absent]
        info.update(n_features=len(orbits), n_offsets=len(cb.offsets), group=len(ac.group_),
                    shells=[[list(o) for o in orb] for orb in orbits])
        return e, info
    elif name == 'ce_cv_img':
        ac = AutoCodebook()
        ac.fit(target['det'], K=K)
        orbits, trip = est_.candidate_clusters(ac.group_)
        fn = lambda L: est_.cluster_features(L, orbits, trip)
        key = (id(lib), 'ce', tuple(map(tuple, orbits)), tuple(trip))
        F = cache.get(key, lambda: est_.library_features(lib, fn))
        sel, _ = cache.get(key + ('sel',), lambda: est_.cv_select(F, lib.grid))
        e, _ = est_.fit_features(fn(target['det']), F, lib.grid, sel)
        names = [str(o) for o in orbits] + trip
        info.update(n_features=len(sel), clusters=[names[j] for j in sel])
        return e, info
    elif name == 'pl_img':
        w = est_.pseudo_likelihood_couplings(target['det'], K=K)
        e = est_.couplings_to_params(w, lib.names)
        info.update(couplings={str(k): float(v) for k, v in w.items()},
                    n_selected=int(sum(abs(v) > 1e-8 for v in w.values())))
        return np.clip(e, lib.grid.min(0), lib.grid.max(0)), info
    elif name == 'kmeans12_img':
        cb = KMeansCodebook(12).fit(target['image'])
        th = cb.histogram(target['image'])
        lh = lib.histograms(cb.histogram, 'image', max_samples=KMEANS_LIB_SAMPLES)
        info['n_bins'] = 12
    elif name == 'nn_direct':
        est = lib.neural.predict(target['image'].astype(float))
        return np.clip(est, lib.grid.min(0), lib.grid.max(0)), dict(n_bins=lib.neural.K)
    elif name == 'nn_codebook':
        nc = lib.neural
        th = nc.histogram(target['image'].astype(float))
        lh = cache.get((id(lib), 'nn'), lambda: lib.histograms(lambda im: nc.histogram(im.astype(float)), 'image'))
        info['n_bins'] = nc.K
    else:
        raise ValueError(name)
    if name == 'auto_ms_img':
        absent, keep, rows = _absent_params(cb, ac, lib)
        sub, _ = fit_params(th, lh[rows], lib.grid[rows][:, keep])
        est = np.zeros(len(lib.names)); est[keep] = sub
        info['fixed_to_zero'] = [lib.names[j] for j in absent]
        return est, info
    est, s2 = fit_params(th, lh, lib.grid)
    if blocks and name in ('physics12_true', 'physics12_img', 'auto_img'):
        src = 'true' if name == 'physics12_true' else 'det'
        be, se = block_uncertainty(target[src], cb.histogram, lh, lib.grid)
        info.update(block_estimates=be.tolist(), stderr=se.tolist())
    return est, info
