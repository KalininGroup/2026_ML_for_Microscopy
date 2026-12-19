"""Synthetic case (f): how many classes? Free BIC (up to 4) × BIC only between 1 and 2 ×
Ashman separation (D > 2) × BIC between 1 and 2 together with D > 2.

Fields of 256 × 256 with spatial correlation (Gaussian filter of 2 px):
- one class: Gaussian (negative control), asymmetric (lognormal, skewness near 1.8) and heavy-tailed
  (t with 3 degrees of freedom);
- two classes (37% and 63%, correlated regions) with d' = 1, 2, 3 and 4; and d' = 3 with one of the
  classes asymmetric.
Ashman D = √2 |μ1 − μ2| / √(σ1² + σ2²), from the mixture of two components, with the EM run to convergence.
Real: Zn fraction from brass EDS (raw and 3 × 3 mean) and log stiffness from polymer FIRE (thin area).

Criterion, written before running (20 seeds): the rule must give 1 class in the three one-class fields and
2 classes with d' ≥ 3 in at least 95% of the seeds; the program adopts the simplest one that passes.

usage: python case_classes.py <Datasets folder>

The 160 combinations of case and seed and the three real maps are independent and deterministic:
they run in a set of single-thread processes, and the numbers are the same as in serial execution.
"""

import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")

n = 256


def field_name(rng, s=2.0, side=n):
    """Generate a standardized spatially correlated field.

    The field has side x side pixels, smoothed by a Gaussian kernel of scale s.
    """
    g = ndi.gaussian_filter(rng.standard_normal((side, side)), s)
    return g / g.std()


def standardize(x):
    """Standardize array to zero mean and unit variance."""
    return (x - x.mean()) / x.std()


def generate(rng, case, side=n):
    """Generate the synthetic field for a given case."""
    if case == "1 class, Gaussian":
        return field_name(rng, side=side)
    if case == "1 class, skewed":
        return np.exp(0.5 * field_name(rng, side=side))
    if case == "1 class, heavy tail":
        chi2_field = sum(field_name(rng, side=side) ** 2 for _ in range(3))
        return field_name(rng, side=side) * np.sqrt(3 / chi2_field)
    phase = field_name(rng, 8.0, side)
    a = phase > np.percentile(phase, 63)
    d = float(case.split("d' = ")[1].split(",")[0])
    x = field_name(rng, side=side)
    if "skewed" in case:
        x = np.where(a, standardize(np.exp(0.5 * field_name(rng, side=side))), x)
    return x + d * a


CASES = [
    "1 class, Gaussian",
    "1 class, skewed",
    "1 class, heavy tail",
    "2 classes, d' = 1",
    "2 classes, d' = 2",
    "2 classes, d' = 3",
    "2 classes, d' = 4",
    "2 classes, d' = 3, one skewed",
]
RULES = ["free BIC", "BIC 1 or 2", "Ashman D > 2", "BIC 1 or 2 and D > 2"]


def decide(x):
    """Fit Gaussian mixtures with 1-4 components, compute BIC and Ashman D, and return decisions per rule."""
    x = x.reshape(-1, 1)
    # the default tolerance (1e-3 per sample) for EM in 4 to 7 iterations, close to the start from k-means, and still
    # marks converged_; with 1e-8 the EM runs to the end (130 to 1200 iterations on these fields) and D changes
    gm = [GaussianMixture(k, tol=1e-8, max_iter=20000, random_state=0).fit(x) for k in (1, 2, 3, 4)]
    failed_fits = [k for k, g in zip((1, 2, 3, 4), gm) if not g.converged_]
    bic = [g.bic(x) for g in gm]
    mu, sd = gm[1].means_.ravel(), np.sqrt(gm[1].covariances_.ravel())
    D = np.sqrt(2) * abs(mu[0] - mu[1]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2)
    k_bic = int(np.argmin(bic)) + 1
    two = bic[1] < bic[0]
    return (
        {
            "free BIC": k_bic,
            "BIC 1 or 2": 2 if two else 1,
            "Ashman D > 2": 2 if D > 2 else 1,
            "BIC 1 or 2 and D > 2": 2 if two and D > 2 else 1,
        },
        D,
        failed_fits,
    )


def synthetic(is_even):
    """Given (case, seed), generate synthetic data and decide."""
    case, s = is_even
    return decide(generate(np.random.default_rng(s), case))


def real_data(folder):
    """Load the real maps (brass Zn fraction and polymer log stiffness)."""
    E = folder / "Brass/data/Brass/EDS"
    cube = np.load(E / "eds_spectral_cube_counts.npy")
    en = np.load(E / "eds_spectral_energy_eV.npy") / 1000.0
    win = lambda e0: cube[..., (en > e0 - 0.1) & (en < e0 + 0.1)].sum(-1)
    fz = win(8.638) / (win(8.048) + win(8.638))
    st = tifffile.imread(folder / "Polymer/data/Polymer/fine_area/SEM_BSD_AFM/fire_stiffness_trace.tif").astype(float)
    return {
        "brass, Zn fraction per pixel": fz,
        "brass, Zn fraction, 3 × 3 mean": ndi.uniform_filter(fz, 3),
        "polymer, log stiffness (FIRE)": np.log(np.clip(st[np.isfinite(st)], 1, None)),
    }


if __name__ == "__main__":  # on Windows child processes reimport the module; only the main one runs from here down
    # Here, not at import: whoever imports the generators does not inherit the fit; the pool processes inherit,
    # and each one loads numpy with a single thread.
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
    with ProcessPoolExecutor(max_workers=min(24, os.cpu_count() or 1)) as ex:
        even_blocks = [(case, s) for case in CASES for s in range(20)]
        maps = real_data(Path(sys.argv[1]))
        real_futures = {name: ex.submit(decide, np.asarray(x, float).ravel()) for name, x in maps.items()}
        synthetic_runs = dict(zip(even_blocks, ex.map(synthetic, even_blocks)))
        not_converged = [k for d, D, failed_fits in synthetic_runs.values() for k in failed_fits]
        print(
            "fraction of the 20 seeds where the rule gives 2 classes or more (free BIC: median k); median Ashman D",
            flush=True,
        )
        ok = {r: True for r in RULES}
        for case in CASES:
            res, Ds = {r: [] for r in RULES}, []
            for s in range(20):
                d, D, _ = synthetic_runs[case, s]
                Ds.append(D)
                for r in RULES:
                    res[r].append(d[r])
            frac = {r: np.mean(np.array(v) >= 2) for r, v in res.items()}
            print(
                f"  {case}: "
                + "; ".join(f"{r} {frac[r]:.0%}" for r in RULES)
                + f"; median k of free BIC {np.median(res['free BIC']):.0f}; D {np.median(Ds):.2f}",
                flush=True,
            )
            for r in RULES:
                if case.startswith("1 class") and frac[r] > 0.05:
                    ok[r] = False
                if ("d' = 3" in case or "d' = 4" in case) and frac[r] < 0.95:
                    ok[r] = False
        print("  verdict: " + "; ".join(f"{r} {'passes' if v else 'fails'}" for r, v in ok.items()))
        print(f"  EM fits without convergence: {len(not_converged)} out of {4 * 20 * len(CASES)}", flush=True)
        print("\nreal data (one sample each):")
        for name, fu in real_futures.items():
            d, D, failed_fits = fu.result()
            not_converged += failed_fits
            print(f"  {name} ({np.size(maps[name])} px): " + "; ".join(f"{r} {d[r]}" for r in RULES) + f"; D {D:.2f}")
        print(f"  EM fits without convergence, adding the synthetic ones: {len(not_converged)}", flush=True)
