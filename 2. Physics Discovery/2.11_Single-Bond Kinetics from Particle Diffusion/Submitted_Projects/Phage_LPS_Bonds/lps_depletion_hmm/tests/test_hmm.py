"""Tests of the per-movie tables (bondkin.generator.build_tables) and the HMM (bondkin.hmm).

    scripts/py -m unittest tests.test_hmm -v

Seeds: 1 (simulated tracks).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from bondkin.generator import R_MAX, build_tables, generator_matrix
from bondkin.hmm import accumulate_posterior, brute_force, track_loglik
from bondkin.ladder import ladder
from bondkin.prep import steps_from_tracks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simtools import simulate_movie  # noqa: E402

SEED = 1


class TestTables(unittest.TestCase):
    def test_tables_basic(self):
        for N in (3, 6, 18):
            with self.subTest(N=N):
                T = build_tables(N, 0.02, 0.03, ladder(0.5, N, 0.25), 1.0, 7, 0.03)
                self.assertTrue(np.allclose(T.P[0], np.eye(N)))
                self.assertTrue(np.allclose(T.P[2], expm(generator_matrix(N, 0.02, 0.03) * 2.0)))
                surv = T.P[1:].sum(2)
                self.assertTrue(np.all(surv <= 1 + 1e-12) and np.all(surv > 0))
                self.assertAlmostEqual(T.pi0.sum(), 1.0)
                self.assertEqual(int(T.pi0.argmax()), 0)
                lev = T.levels_um2_s
                self.assertTrue(np.all(T.Dbar[1:] <= lev.max() + 1e-15))
                self.assertTrue(np.all(T.Dbar[1:] >= lev.min() - 1e-15))
                self.assertTrue(np.allclose(np.diagonal(T.Dbar[1])[[0, -1]], lev[[0, -1]], rtol=0.05))
                self.assertTrue(np.allclose(T.beta_end[0], 1.0))
                self.assertEqual(T.beta_end.shape, (R_MAX + 1, N))

    def test_end_vector_no_gaps(self):
        """Without gaps the end vector is the probability of detaching in the next interval."""
        T = build_tables(6, 0.02, 0.05, ladder(0.5, 6, 0.25), 1.0, 7, 0.0)
        for r in range(1, R_MAX + 1):
            self.assertTrue(np.allclose(T.beta_end[r], 1.0 - T.P[1].sum(1)))


class TestHMM(unittest.TestCase):
    def setUp(self):
        self.tables = build_tables(3, 0.08, 0.15, ladder(0.4, 3, 0.25), 1.0, 7, 0.05)

    def test_against_enumeration(self):
        rng = np.random.default_rng(SEED)
        T = self.tables
        for trial in range(6):
            L = 7
            dframe = np.r_[0, rng.integers(1, 4, L - 1)]
            r2 = rng.exponential(4 * 0.2 * dframe.clip(1)) * (trial != 5) + 1e-3
            r_end = int(rng.integers(0, R_MAX + 1))
            s = float(np.exp(rng.normal(0, 0.15)))
            ll_ref, marg_ref = brute_force(dframe, r2, r_end, s, T, 0.002)

            class _S:  # minimal MovieSteps stand-in for one track
                track_start = np.array([0, L])
                censored = np.array([r_end == 0])
                frames_after_end = np.array([r_end])
            st = _S()
            st.dframe, st.r2_um2 = dframe, r2
            ll = track_loglik(st, T, np.array([s]), 0.002, p_floor=0.0)
            gam = np.zeros((L, 3))
            ll2 = accumulate_posterior(st, T, np.array([s]), np.array([1.0]), 0.002, gam, p_floor=0.0)
            self.assertAlmostEqual(ll[0], ll_ref, delta=1e-10)
            self.assertAlmostEqual(ll2[0], ll_ref, delta=1e-10)
            self.assertLess(np.abs(gam - marg_ref).max(), 1e-10)

    def test_outlier_step_does_not_underflow(self):
        class _S:
            track_start = np.array([0, 3])
            censored = np.array([True])
            frames_after_end = np.array([0])
            dframe = np.array([0, 1, 1])
            r2_um2 = np.array([0.0, 500.0, 1e-4])
        ll = track_loglik(_S(), self.tables, np.array([1.0]), 0.0)
        self.assertTrue(np.isfinite(ll[0]))

    def test_simulated_movie(self):
        """On a simulated movie the true parameters beat wrong ones and the posterior mode is
        right most of the time; the band cut-off changes nothing measurable."""
        rng = np.random.default_rng(SEED)
        N, dt, nf = 6, 1.0, 1200
        lev = ladder(0.5, N, 0.25)
        tracks, _ = simulate_movie(n_particles=150, n_sites=N, kon=0.02, kloss=0.02, levels=lev,
                                   dt_s=dt, n_frames=nf, rng=rng, sigma2_um2=5e-4, p_gap=0.02)
        st = steps_from_tracks(tracks, dt_s=dt, n_frames=nf)
        ones = np.ones(st.n_tracks)
        T0 = build_tables(N, 0.02, 0.02, lev, dt, int(st.dframe.max()), 0.02)
        ll0 = track_loglik(st, T0, ones, 5e-4)
        ll_exact = track_loglik(st, T0, ones, 5e-4, p_floor=0.0)
        self.assertLess(np.abs(ll0 - ll_exact).max(), 1e-6)
        for kon, kloss, D in ((0.01, 0.02, 0.5), (0.02, 0.04, 0.5), (0.02, 0.02, 0.6)):
            T1 = build_tables(N, kon, kloss, ladder(D, N, 0.25), dt, int(st.dframe.max()), 0.02)
            self.assertGreater(ll0.sum(), track_loglik(st, T1, ones, 5e-4).sum() + 10)
        gam = np.zeros((st.n_positions, N))
        accumulate_posterior(st, T0, ones, ones, 5e-4, gam)
        self.assertTrue(np.allclose(gam.sum(1), 1.0))
        share = np.mean(gam.argmax(1) + 1 == st.bonds)
        self.assertGreater(share, 0.5)


if __name__ == "__main__":
    unittest.main()
