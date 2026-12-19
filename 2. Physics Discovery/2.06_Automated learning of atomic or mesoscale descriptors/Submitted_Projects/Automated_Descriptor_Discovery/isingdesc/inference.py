"""Simulation library and statistical-distance parameter fitting.

The library holds, for every parameter point, MC samples as (true lattice, rendered
image, lattice detected from the image).  Any descriptor that maps a lattice or an
image to a histogram can then be scored against a target with the statistical distance
s(p, q) = arccos(sum_i sqrt(p_i q_i)) (Wootters / Bhattacharyya angle, as in Vlcek 2017).
The estimate is the vertex of a local quadratic fit of s^2 around the grid minimum.
"""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from .simulate import kawasaki_mc
from .render import render_stm
from .lattice import image_to_lattice


def statistical_distance(p, q):
    p = np.asarray(p, float); q = np.asarray(q, float)
    p = p / p.sum(); q = q / q.sum()
    return float(np.arccos(np.clip(np.sqrt(p * q).sum(), 0.0, 1.0)))


DEFAULT_MC = dict(n=48, x_se=0.45, sweeps=450, burn=150, sample_every=30)


def make_sample_set(params, seed, mc=DEFAULT_MC, noise=0.12, pitch=8, keep_images=True,
                    detect=True, amps=None):
    """Simulate one MC run at params (dict with w0, w1, dwx) -> list of sample dicts."""
    _, samples = kawasaki_mc(seed=seed, **mc, **params)
    rng = np.random.default_rng(10_000 + seed)
    out = []
    for s in samples:
        img = render_stm(s, pitch=pitch, noise=noise, rng=rng, amps=amps)
        det = image_to_lattice(img, n_species=len(amps) if amps else 2)[0] if detect else None
        out.append(dict(true=s, det=det, image=img.astype(np.float16) if keep_images else None))
    return out


def _init_worker():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def process_pool(workers=None):
    """Spawn-based pool (fork after OpenMP/BLAS threads start can deadlock), 1 thread/worker."""
    import multiprocessing as mp
    return ProcessPoolExecutor(workers or min(16, os.cpu_count() or 1),
                               mp_context=mp.get_context('spawn'), initializer=_init_worker)


def _job(args):
    return make_sample_set(*args)


class Library:
    """Grid of parameter points -> list of samples (MC + render + detection)."""

    def __init__(self, grid, names=('w0',), fixed=None, n_runs=2, seed=0, mc=DEFAULT_MC,
                 noise=0.12, keep_images=True, workers=None, amps=None):
        self.grid = np.atleast_2d(np.asarray(grid, float))
        if self.grid.shape[0] == 1 and len(names) == 1:
            self.grid = self.grid.T
        self.names, self.fixed = tuple(names), dict(fixed or {})
        self.n_runs, self.seed, self.mc, self.noise = n_runs, seed, mc, noise
        self.keep_images, self.amps = keep_images, amps
        self.K = len(amps) if amps else 2
        self.workers = workers or min(16, os.cpu_count() or 1)

    def params_at(self, i):
        p = dict(w0=0.0, w1=0.0, dwx=0.0)
        p.update(self.fixed)
        p.update({n: float(v) for n, v in zip(self.names, self.grid[i])})
        return p

    def build(self):
        jobs = [(self.params_at(i), self.seed + 1000 * i + r, self.mc, self.noise, 8, self.keep_images, True,
                 self.amps)
                for i in range(len(self.grid)) for r in range(self.n_runs)]
        with process_pool(self.workers) as ex:
            res = list(ex.map(_job, jobs, chunksize=1))
        self.samples = [sum(res[i * self.n_runs:(i + 1) * self.n_runs], []) for i in range(len(self.grid))]
        return self

    def histograms(self, fn, source='det', max_samples=None):
        """fn: lattice-or-image -> histogram. Returns (P, n_bins) mean histograms.
        max_samples: use only an evenly spaced subset of the samples at each point."""
        def pick(pts):
            if max_samples is None or len(pts) <= max_samples:
                return pts
            return [pts[i] for i in np.linspace(0, len(pts) - 1, max_samples).round().astype(int)]
        return np.array([np.mean([fn(s[source]) for s in pick(pts)], axis=0) for pts in self.samples])


def refine_grid(loss, grid):
    """Grid minimum of a loss + local quadratic refinement (1-D parabola / 2-D quadric)."""
    grid = np.asarray(grid, float)
    s2 = np.asarray(loss, float)
    i0 = int(np.argmin(s2))
    k = grid.shape[1]
    axes = [np.unique(grid[:, j]) for j in range(k)]
    steps = np.array([np.diff(a).min() if len(a) > 1 else 1.0 for a in axes])
    near = np.all(np.abs(grid - grid[i0]) <= 1.5 * steps + 1e-9, axis=1)
    X = (grid[near] - grid[i0]) / steps
    est = grid[i0].copy()
    if k == 1 and near.sum() >= 3:
        A = np.column_stack([np.ones(len(X)), X[:, 0], X[:, 0] ** 2])
        c, *_ = np.linalg.lstsq(A, s2[near], rcond=None)
        if c[2] > 0:
            est[0] = grid[i0, 0] + np.clip(-c[1] / (2 * c[2]), -1, 1) * steps[0]
    elif k == 2 and near.sum() >= 6:
        x, y = X[:, 0], X[:, 1]
        A = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
        c, *_ = np.linalg.lstsq(A, s2[near], rcond=None)
        H = np.array([[2 * c[3], c[4]], [c[4], 2 * c[5]]])
        if np.all(np.linalg.eigvalsh(H) > 0):
            d = np.clip(np.linalg.solve(H, -c[1:3]), -1, 1)
            est = grid[i0] + d * steps
    return np.clip(est, grid.min(0), grid.max(0)), s2


def fit_params(target_hist, lib_hists, grid):
    """Statistical-distance fit of a histogram descriptor. Returns (estimate, s^2 per grid point)."""
    s2 = np.array([statistical_distance(target_hist, h) ** 2 for h in lib_hists])
    return refine_grid(s2, grid)


def block_uncertainty(data, hist_fn, lib_hists, grid, n_blocks=3):
    """The notebook's finite-area error bar: split the field of view into n x n blocks, fit each
    block separately.  Returns (block estimates (n*n, k), standard error of the full-image
    estimate = sd(blocks) / sqrt(n*n))."""
    H, W = data.shape[:2]
    bh, bw = H // n_blocks, W // n_blocks
    ests = []
    for i in range(n_blocks):
        for j in range(n_blocks):
            h = hist_fn(data[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw])
            ests.append(fit_params(h, lib_hists, grid)[0])
    ests = np.array(ests)
    return ests, ests.std(0, ddof=1) / np.sqrt(len(ests))
