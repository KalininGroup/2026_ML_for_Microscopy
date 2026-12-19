"""Checks of bondkin.generator (generator with killing, Van Loan integrals, first-step D) and of
bondkin.spread (recovery of the particle rate spread on a simulated movie).

    scripts/py -m unittest tests.test_generator_spread -v

Seed 1 (simulated checks in tests).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm

from bondkin.generator import (
    expected_first_step_d, generator_matrix, landing_start_vector, van_loan,
)
from bondkin.ladder import ladder
from bondkin.prep import steps_from_tracks
from bondkin.spread import fit_spread, track_rate_stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simtools import simulate_movie  # noqa: E402

SEED = 1


class TestGenerator(unittest.TestCase):
    def test_rows_and_killing(self):
        for N in (6, 18):
            Q = generator_matrix(N, 0.012, 0.015)
            self.assertEqual(Q.shape, (N, N))
            rows = Q.sum(1)
            self.assertAlmostEqual(rows[0], -0.015)            # only k = 1 leaks (detachment)
            np.testing.assert_allclose(rows[1:], 0.0, atol=1e-15)
            P = expm(Q * 1.0)
            surv = P.sum(1)
            self.assertTrue(np.all(surv <= 1 + 1e-12) and np.all(surv > 0))
            self.assertLess(surv[0], surv[-1])

    def test_van_loan_against_quadrature(self):
        Q = generator_matrix(6, 0.02, 0.03)
        D = np.diag(ladder(0.5, 6, 0.25))
        P, G = van_loan(Q, D, 2.0)
        ref, _ = quad_vec(lambda s: expm(Q * s) @ D @ expm(Q * (2.0 - s)), 0.0, 2.0, epsrel=1e-10)
        np.testing.assert_allclose(G, ref, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(P, expm(Q * 2.0), rtol=1e-10)

    def test_first_step_limits(self):
        lev = ladder(0.5, 6, 0.25)
        # no binding: the first step is at k = 1 throughout
        self.assertAlmostEqual(expected_first_step_d(6, 1e-12, 0.01, lev, 1.0), lev[0], places=8)
        # binding lowers it, more at dt = 5 s than at dt = 1 s
        d1 = expected_first_step_d(6, 0.017, 0.02, lev, 1.0)
        d5 = expected_first_step_d(6, 0.017, 0.02, lev, 5.0)
        self.assertLess(d1, lev[0])
        self.assertLess(d5, d1)
        pi0 = landing_start_vector(generator_matrix(6, 0.017, 0.02), 1.0)
        self.assertAlmostEqual(pi0.sum(), 1.0)
        self.assertGreater(pi0[0], 0.9)


class TestSpread(unittest.TestCase):
    def test_recovery_of_rate_spread(self):
        rng = np.random.default_rng(SEED)
        N, tau = 6, 0.2
        tracks, truth = simulate_movie(
            n_particles=1500, n_sites=N, kon=0.012, kloss=0.008, levels=ladder(0.5, N, 0.25),
            dt_s=1.0, n_frames=3600, rng=rng, tau_rates=tau)
        st = steps_from_tracks(tracks, dt_s=1.0, n_frames=3600)
        stats = track_rate_stats(st, st.bonds, N)
        f_up = fit_spread(stats["n_up"], stats["mu_up"], "gamma")
        f_loss = fit_spread(stats["n_loss"], stats["mu_loss"], "gamma")
        f_pois = fit_spread(stats["n_up"], stats["mu_up"], "poisson")
        self.assertLess(abs(f_up.tau - tau), 0.06, f_up)
        self.assertLess(abs(f_loss.tau - tau), 0.08, f_loss)
        self.assertGreater(f_up.loglik - f_pois.loglik, 5)
        self.assertLess(abs(f_up.multiplier - 1), 0.1)


if __name__ == "__main__":
    unittest.main()
