"""Decide where to measure next, and compare that fairly with simple baselines.

Every strategy gets the same starting points, the same number of measurements and the same
model. Only the rule for choosing the next point differs, so a lower error comes from the rule.
"""
import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

STRATEGIES = ("random", "spread", "uncertainty", "ucb")
# random       pick any unmeasured pixel
# spread       pick the pixel farthest from all measured ones (an even grid, uses no model)
# uncertainty  pick where the model is least sure  -> best for mapping the whole sample
# ucb          pick where the value may be highest -> best for finding the strongest signal


@dataclass
class Run:
    strategy: str
    measured: np.ndarray  # (n, 2) pixel positions in the order they were measured
    values: np.ndarray  # property at those positions
    rmse: list = field(default_factory=list)  # map error after the seed points, then after each new point
    gap: list = field(default_factory=list)  # 0 = strongest pixel found, 1 = only the weakest found
    coords: np.ndarray = None  # (m, 2) every pixel that could be measured
    prediction: np.ndarray = None  # model prediction at coords after the last point
    truth: np.ndarray = None  # true property at coords (scoring only)


def band_sum(energy, low, high):
    """Property = total signal between two energies. Replace it with whatever the challenge asks for."""
    start, stop = np.abs(np.asarray(energy) - low).argmin(), np.abs(np.asarray(energy) - high).argmin()
    return lambda spectrum: float(np.sum(spectrum[start:stop]))


def extract_patches(image, window):
    """Return the image patch around every pixel that has a full window, and those pixels' positions."""
    if window % 2 == 0:
        raise ValueError("window must be odd so that the patch has a centre pixel")
    half = window // 2
    patches = np.lib.stride_tricks.sliding_window_view(np.asarray(image, dtype=float), (window, window))
    rows, cols = np.mgrid[0 : patches.shape[0], 0 : patches.shape[1]]
    coords = np.column_stack([rows.ravel(), cols.ravel()]) + half
    return patches.reshape(-1, window, window), coords


def default_features(image, window, n_components=5):
    """Pixel brightness, patch appearance (PCA) and position. Uses only the overview image, never the spectra."""
    patches, coords = extract_patches(image, window)
    flat = patches.reshape(len(patches), -1)
    appearance = PCA(n_components=min(n_components, *flat.shape), random_state=0).fit_transform(flat)
    appearance = appearance / appearance[:, 0].std()
    position = (coords - coords.mean(0)) / coords.std(0)
    own = flat[:, flat.shape[1] // 2]
    brightness = (own - own.mean()) / own.std()
    return np.column_stack([brightness, appearance, position]), coords


def patch_pixels(image, window):
    """Every pixel of the patch, scaled to 0-1. For models that learn their own features, such as DKL."""
    patches, coords = extract_patches(image, window)
    return (patches.reshape(len(patches), -1) - patches.min()) / np.ptp(patches), coords


class GPModel:
    """Gaussian process. Swap in another model by offering the same fit and predict methods."""

    def __init__(self, refit_every=5):
        self.refit_every, self._kernel, self._fits = refit_every, None, 0

    def fit(self, x, y):
        tune = self._fits % self.refit_every == 0
        if tune:  # start from the defaults: reusing the last kernel can leave the model predicting only the average
            kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(1.0, (0.1, 30.0), nu=2.5) + WhiteKernel(1e-2, (1e-5, 1.0))
        else:
            kernel = self._kernel
        self._gp = GaussianProcessRegressor(kernel, normalize_y=True, optimizer="fmin_l_bfgs_b" if tune else None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # few points: a kernel setting may sit on its limit
            self._gp.fit(x, y)
        self._kernel, self._fits = self._gp.kernel_, self._fits + 1

    def predict(self, x):
        return self._gp.predict(x, return_std=True)


def choose_next(strategy, free, coords, measured, mean, std, rng, beta=2.0):
    """Index of the next pixel. Sees only predictions and positions, never the true map."""
    if strategy == "random":
        return int(rng.choice(free))
    if strategy == "spread":
        distance = np.linalg.norm(coords[free][:, None] - coords[measured][None], axis=2).min(axis=1)
        return int(free[distance.argmax()])
    if strategy == "uncertainty":
        return int(free[std[free].argmax()])
    if strategy == "ucb":
        return int(free[(mean[free] + beta * std[free]).argmax()])
    raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")


def run_experiment(twin, property_fn, strategy, n_seed=10, budget=50, seed=0, window=11, make_model=GPModel, make_features=default_features):
    """Measure n_seed shared random points, then budget more points chosen by the strategy."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    features, coords = make_features(twin.overview(), window)
    if n_seed + budget > len(coords):
        raise ValueError(f"{n_seed + budget} measurements asked for, only {len(coords)} pixels available")
    model = make_model()
    rng = np.random.default_rng([seed, 1])
    measured = [int(i) for i in np.random.default_rng([seed, 0]).choice(len(coords), n_seed, replace=False)]
    values = [property_fn(twin.measure(*coords[i])) for i in measured]

    spectra = twin.full_spectra_for_scoring()
    truth = np.array([property_fn(spectra[r, c]) for r, c in coords])
    run = Run(strategy, None, None, coords=coords, truth=truth)
    for step in range(budget + 1):
        model.fit(features[measured], np.array(values))
        mean, std = model.predict(features)
        run.rmse.append(float(np.sqrt(np.mean((mean - truth) ** 2))))
        run.gap.append(float((truth.max() - truth[measured].max()) / np.ptp(truth)))
        if step == budget:
            break
        free = np.setdiff1d(np.arange(len(coords)), measured)
        chosen = choose_next(strategy, free, coords, measured, mean, std, rng)
        values.append(property_fn(twin.measure(*coords[chosen])))
        measured.append(chosen)
    run.measured, run.values, run.prediction = coords[measured], np.array(values), mean
    return run


def compare(make_twin, property_fn, strategies=STRATEGIES, seeds=(0, 1, 2, 3, 4), **settings):
    """Run every strategy with every seed. Returns a summary table and all the runs."""
    runs = {s: [run_experiment(make_twin(), property_fn, s, seed=k, **settings) for k in seeds] for s in strategies}
    table = {}
    for strategy, group in runs.items():
        rmse, gap = np.array([r.rmse[-1] for r in group]), np.array([r.gap[-1] for r in group])
        table[strategy] = {
            "final_rmse_mean": float(rmse.mean()),
            "final_rmse_std": float(rmse.std(ddof=1)) if len(rmse) > 1 else float("nan"),
            "final_rmse_relative": float(rmse.mean() / group[0].truth.std()),
            "final_gap_mean": float(gap.mean()),
        }
    return table, runs
