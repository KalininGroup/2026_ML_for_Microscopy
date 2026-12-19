"""How precisely can the position of a buried line be measured from a BSE line scan?

The line scan is a template eta(x - x0). With N electrons per pixel the BSE count
in pixel i is Poisson with mean N * eta(x_i - x0). The Cramer-Rao bound on x0 is

    sigma_x0 >= 1 / sqrt( sum_i N * eta'(x_i)^2 / eta(x_i) )

which scales as 1 / sqrt(N). We also check the bound by simulating noisy scans
and fitting x0 by least squares against the template.
"""
import numpy as np

from .mc import simulate


def symmetric_profile(sample, E0, half_width=250.0, step=10.0, n=3000, seed=11, **kw):
    """BSE yield profile across a line centred at x = 0, using mirror symmetry.

    All positions share the same per-electron random streams (same seed), so the
    statistical noise is smooth along x and the derivative is well behaved.
    Returns (xs, eta) on a symmetric grid.
    """
    xr = np.arange(0.0, half_width + step / 2, step)
    eta_r = np.array([simulate(sample, E0, n=n, x=x, seed=seed, **kw).eta() for x in xr])
    xs = np.concatenate([-xr[:0:-1], xr])
    eta = np.concatenate([eta_r[:0:-1], eta_r])
    return xs, eta


def crb(xs, eta, n_per_px):
    """Cramer-Rao bound (nm) on the line position for a scan sampled at `xs`."""
    d = np.gradient(eta, xs)
    info = n_per_px * np.sum(d * d / np.maximum(eta, 1e-9))
    return 1.0 / np.sqrt(info) if info > 0 else np.inf


def fit_position(xs, template, counts, n_per_px, search=30.0, fine=0.05):
    """Least-squares (Poisson-weighted) fit of a shift x0 of `template` to `counts`."""
    def chi2(shift):
        model = n_per_px * np.interp(xs - shift, xs, template)
        return np.sum((counts - model) ** 2 / np.maximum(model, 1.0))

    grid = np.arange(-search, search + 1e-9, 1.0)
    c = np.array([chi2(s) for s in grid])
    s0 = grid[np.argmin(c)]
    grid = np.arange(s0 - 1.0, s0 + 1.0 + 1e-9, fine)
    c = np.array([chi2(s) for s in grid])
    return grid[np.argmin(c)]


def simulate_fits(xs, eta, n_per_px, trials=400, true_shift=0.0, rng=None):
    """Std of fitted positions over `trials` Poisson-noisy scans (nm)."""
    rng = np.random.default_rng(rng)
    mean = n_per_px * np.interp(xs - true_shift, xs, eta)
    fits = np.array([fit_position(xs, eta, rng.poisson(mean), n_per_px) for _ in range(trials)])
    return fits.std(ddof=1), fits.mean() - true_shift
