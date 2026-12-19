"""Synthetic case (f) at the EDS size of the brass sample: the D > 2 rule on 90 × 90 = 8100-point fields.

Case f (case_classes.py) validated the rule at 256 × 256. The brass Zn fraction map has 90 × 90 pixels. Here the same
generators run with side 90 and the same two-component fit from case_classes.decide, over 20 seeds per case.
There is no switching criterion: the script measures the reach of the already adopted rule, and does not test a new
rule. Besides D, it records the weight of the smaller component in each split, because Ashman separation does not
look at weights.

usage: python case_classes_n90.py
"""

import io
import sys

import numpy as np
from sklearn.mixture import GaussianMixture

from case_classes import CASES, generate

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")


def fit_model(x):
    """Fit a two-component Gaussian mixture to 1D data.

    Return Ashman separation D, the smaller component weight, and convergence flag.
    """
    gm = GaussianMixture(2, tol=1e-8, max_iter=20000, random_state=0).fit(x.reshape(-1, 1))
    mu, sd = gm.means_.ravel(), np.sqrt(gm.covariances_.ravel())
    return (
        float(np.sqrt(2) * abs(mu[0] - mu[1]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2)),
        float(gm.weights_.min()),
        gm.converged_,
    )


if __name__ == "__main__":
    print(
        "90 × 90 points, 20 seeds: fraction with D > 2; median and maximum D; "
        "weight of the smaller component in splits",
        flush=True,
    )
    n_not_converged = 0
    for case in CASES:
        r = [fit_model(generate(np.random.default_rng(s), case, side=90)) for s in range(20)]
        D = np.array([d for d, _, _ in r])
        p = np.array([w for _, w, _ in r])[D > 2]
        n_not_converged += sum(not c for _, _, c in r)
        weights = (f"{p.min():.3f}", f"{p.max():.3f}") if p.size else ("-", "-")
        print(
            f"  {case}: Ashman D > 2 {np.mean(D > 2):.0%}; "
            f"median D {np.median(D):.2f}; "
            f"maximum D {D.max():.2f}; "
            f"minimum smaller-component weight in splits {weights[0]}; "
            f"maximum smaller-component weight in splits {weights[1]}",
            flush=True,
        )
    print(f"  EM fits not converged: {n_not_converged} of {20 * len(CASES)}")
