# small gaussian-process loop for "pick the next measurement" problems.
# works on a fixed list of candidate points, which covers parameter tuning (1-3 knobs on a grid)
# and spatial sampling (candidates = pixel coordinates)
import warnings
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def make_gp(n_dims):
    k = ConstantKernel(1.0) * Matern(length_scale=np.ones(n_dims), nu=2.5) + WhiteKernel(1e-3)
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=1, random_state=0)


def scale(X, lo, hi):
    return (np.asarray(X, float) - lo) / (hi - lo)


def acquire(gp, Xc, y_best, kind="ei", minimize=True, beta=2.0):
    mu, sd = gp.predict(Xc, return_std=True)
    sd = np.maximum(sd, 1e-9)
    if kind == "ucb":
        return -(mu - beta * sd) if minimize else mu + beta * sd
    if kind == "std":  # pure exploration, for mapping
        return sd
    imp = (y_best - mu) if minimize else (mu - y_best)
    z = imp / sd
    return imp * norm.cdf(z) + sd * norm.pdf(z)


def run(f, candidates, n_init=4, n_iter=12, kind="ei", minimize=True, seed=0, verbose=True):
    """f(x) -> float. candidates is (N, d) in real units. returns X, y, gp"""
    C = np.asarray(candidates, float)
    if C.ndim == 1:
        C = C[:, None]
    lo, hi = C.min(0), C.max(0)
    hi = np.where(hi > lo, hi, lo + 1)
    Cs = scale(C, lo, hi)
    rng = np.random.default_rng(seed)
    idx = list(rng.choice(len(C), n_init, replace=False))
    y = [f(C[i]) for i in idx]
    gp = make_gp(C.shape[1])
    for it in range(n_iter):
        gp.fit(Cs[idx], y)
        best = min(y) if minimize else max(y)
        a = acquire(gp, Cs, best, kind, minimize)
        a[idx] = -np.inf
        i = int(np.argmax(a))
        idx.append(i)
        y.append(f(C[i]))
        if verbose:
            print(f"iter {it}: x={C[i]}, y={y[-1]:.4g}, best={min(y) if minimize else max(y):.4g}")
    gp.fit(Cs[idx], y)
    gp.lo, gp.hi = lo, hi
    return C[idx], np.array(y), gp
