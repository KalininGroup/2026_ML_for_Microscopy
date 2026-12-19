"""Tests of the WP6 model choice (bondkin.select): the marginal likelihood, the N rule on
simulated movies with known N, and the soft balanced class assignment.

    scripts/py -m unittest tests.test_select -v

Seeds: 11 (N = 6 movie), 12 (N = 18 movie), 13 (balance). The simulator is tests/simtools.py.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bondkin.fit import _log_prior, _Movie, fit_at, fit_movie, initial_guess
from bondkin.ladder import ladder
from bondkin.nuisance import estimate_nuisance
from bondkin.prep import steps_from_tracks
from bondkin.select import balance, choose_n, marginal_loglik

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simtools import simulate_movie  # noqa: E402

TAU = 0.13


def _movie(seed: int, N: int, n_particles: int = 160, nf: int = 1200):
    rng = np.random.default_rng(seed)
    tracks, _ = simulate_movie(n_particles=n_particles, n_sites=N, kon=0.02, kloss=0.008,
                               levels=ladder(0.6, N, 0.2), dt_s=1.0, n_frames=nf, rng=rng,
                               tau_s=TAU, sigma2_um2=5e-4, p_gap=0.02)
    return steps_from_tracks(tracks, dt_s=1.0, n_frames=nf)


class TestMarginal(unittest.TestCase):
    def test_against_dense_quadrature(self):
        st = _movie(11, 6, n_particles=60, nf=600)
        nu = estimate_nuisance(st)
        f = fit_at(st, 6, 0.2, nu.sigma2_um2, nu.p_gap, TAU, 0.02, 0.008, 0.6)
        ell = marginal_loglik(st, f, nodes=7)
        # brute force: trapezoid over a wide x grid, track by track
        m = _Movie(st, 6, 0.2, nu.sigma2_um2, nu.p_gap)
        theta = np.log([0.02, 0.008, 0.6])
        v = float(np.log1p(TAU**2))
        xs = np.linspace(-0.8, 0.8, 321)
        vals = np.stack([m.ll(theta, np.full(st.n_tracks, x)) + _log_prior(np.full(1, x), v)
                         for x in xs])
        mx = vals.max(0)
        brute = float((mx + np.log(np.trapezoid(np.exp(vals - mx), xs, axis=0))).sum())
        self.assertAlmostEqual(ell, brute, delta=0.05 + 1e-4 * abs(brute))


class TestChooseN(unittest.TestCase):
    def _margin(self, seed: int, N: int) -> float:
        st = _movie(seed, N)
        nu = estimate_nuisance(st)
        ell = {}
        for n in (6, 18):
            init = initial_guess(st, n, 0.2, nu.sigma2_um2, nu.p_gap, nu.D_first_um2_s, 10, 0.81)
            f = fit_movie(st, n, 0.2, nu.sigma2_um2, nu.p_gap, TAU, init, free_delta=True)
            ell[n] = marginal_loglik(st, f)
        d = choose_n(ell)
        print(f"true N = {N}: margin {d['margin_ll']:.1f}, chosen {d['n_sites']}")
        self.assertEqual(d["n_sites"], N)
        return d["margin_ll"]

    def test_n6_movie(self):
        self.assertLess(self._margin(11, 6), -3.0)

    def test_n18_movie(self):
        self.assertGreater(self._margin(12, 18), 3.0)

    def test_prior(self):
        self.assertAlmostEqual(choose_n({6: 0.0, 18: 0.0})["p_n18"], 0.5)
        self.assertEqual(choose_n({6: 0.0, 18: 1.0}, prior_p18=0.1)["n_sites"], 6)


class TestBalance(unittest.TestCase):
    def test_sinkhorn(self):
        rng = np.random.default_rng(13)
        p = rng.dirichlet(np.full(3, 0.5), size=30)
        p[0] = [1 - 2e-9, 1e-9, 1e-9]   # a confident movie
        lp = pd.DataFrame(np.log(p), columns=["A", "B", "C"])
        q = balance(lp, per_class=10.0)
        np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-9)
        np.testing.assert_allclose(q.sum(axis=0), 10.0, atol=1e-6)
        self.assertGreater(q.iloc[0]["A"], 0.999)


if __name__ == "__main__":
    unittest.main()
