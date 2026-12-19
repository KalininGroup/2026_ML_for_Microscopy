"""Recovery test of the class hierarchy over f = kdig/kloss (bondkin.hierarchy) on synthetic
per-movie likelihoods with known truth.

    scripts/py -m unittest tests.test_hierarchy -v

Seed: 31. Four classes of ten movies: one without cleavage (f = 0), three with logit f ~ N(μ_g,
0.3²). Each movie's likelihood of f is Gaussian in f with an sd between 0.05 (strongly depleted)
and 0.6 (nearly flat), truncated to [0, 1], as the profiles of WP5 are.
"""

from __future__ import annotations

import unittest

import numpy as np

from bondkin.hierarchy import (F_GRID, class_posteriors, class_prior_f, fit_hyper,
                               movie_posterior)


class TestHierarchy(unittest.TestCase):
    def test_recovery(self):
        rng = np.random.default_rng(31)
        mus = [None, -0.5, 0.0, 0.8]
        n_per, G = 10, 4
        logM, R, f_true, sds = [], [], [], []
        for g, mu in enumerate(mus):
            for _ in range(n_per):
                f = 0.0 if mu is None else 1 / (1 + np.exp(-rng.normal(mu, 0.3)))
                sd = rng.uniform(0.05, 0.6)
                obs = f + rng.normal(0, sd)
                lm = -0.5 * ((F_GRID - obs) / sd) ** 2
                logM.append(np.repeat((lm - lm.max())[None, :], G, 0))
                r = np.zeros(G)
                r[g] = 1
                R.append(r)
                f_true.append(f)
                sds.append(sd)
        logM, R, f_true = np.array(logM), np.array(R), np.array(f_true)
        h, terms = fit_hyper(logM, R)
        cp = class_posteriors(h, terms)
        self.assertGreater(cp["p_zero"][0], 0.9, cp["p_zero"])
        self.assertTrue(np.all(cp["p_zero"][1:] < 0.05), cp["p_zero"])
        # leave-one-out posteriors: zero class answered near 0, others near their f
        err_h, err_flat = [], []
        for i in range(len(f_true)):
            pg = class_prior_f(h, class_posteriors(h, terms, i, R))
            post, _ = movie_posterior(logM[i], R[i], pg)
            flat = np.exp(logM[i, 0])
            flat /= flat.sum()
            err_h.append(abs(F_GRID @ post - f_true[i]))
            err_flat.append(abs(F_GRID @ flat - f_true[i]))
        print(f"hyper {h}; mean |f error| hierarchy {np.mean(err_h):.3f}, "
              f"flat prior {np.mean(err_flat):.3f}")
        self.assertLess(np.mean(err_h), 0.7 * np.mean(err_flat))


if __name__ == "__main__":
    unittest.main()
