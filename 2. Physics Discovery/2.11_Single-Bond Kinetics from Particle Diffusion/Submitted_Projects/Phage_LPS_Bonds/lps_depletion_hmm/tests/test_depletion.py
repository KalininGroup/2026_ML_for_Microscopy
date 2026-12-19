"""Tests of the LPS-depletion machinery (bondkin.depletion; leveled tables in bondkin.hmm).

    scripts/py -m unittest tests.test_depletion -v

Seeds: 1 (enumeration), 2 (landing process). The recovery of κ by the binding clock on full
twins is in scripts/run_depletion_twin.py (too slow for a unit test).
"""

from __future__ import annotations

import unittest

import numpy as np

from bondkin.depletion import (bond_load, c_of_t, kappa_from_c_end, landing_loglik,
                               read_profile, time_bins)
from bondkin.generator import R_MAX, build_leveled_tables, build_tables
from bondkin.hmm import StepLevels, accumulate_posterior, brute_force, track_loglik
from bondkin.ladder import ladder
from bondkin.prep import steps_from_tracks

import pandas as pd


class _OneTrack:
    def __init__(self, dframe, r2, r_end):
        L = len(dframe)
        self.track_start = np.array([0, L])
        self.censored = np.array([r_end == 0])
        self.frames_after_end = np.array([r_end])
        self.dframe, self.r2_um2 = np.asarray(dframe), np.asarray(r2)


class TestLeveledHMM(unittest.TestCase):
    def test_equal_levels_match_constant_tables(self):
        lev = ladder(0.4, 6, 0.25)
        T1 = build_tables(6, 0.02, 0.03, lev, 1.0, 7, 0.02)
        TL = build_leveled_tables(6, 0.02, 0.03, lev, 1.0, 7, 0.02, np.ones(4))
        rng = np.random.default_rng(1)
        L = 40
        st = _OneTrack(np.r_[0, rng.integers(1, 3, L - 1)], rng.exponential(0.5, L), 3)
        levels = StepLevels(rng.integers(0, 4, L), np.array([2]), np.array([3]))
        a = track_loglik(st, T1, np.array([1.1]), 1e-3)
        b = track_loglik(st, TL, np.array([1.1]), 1e-3, levels=levels)
        self.assertAlmostEqual(a[0], b[0], places=10)

    def test_levels_against_enumeration(self):
        rng = np.random.default_rng(1)
        N = 3
        TL = build_leveled_tables(N, 0.08, 0.15, ladder(0.4, N, 0.25), 1.0, 7, 0.05,
                                  np.array([1.0, 0.7, 0.4]))
        for trial in range(4):
            L = 6
            dframe = np.r_[0, rng.integers(1, 3, L - 1)]
            r2 = rng.exponential(0.8, L) + 1e-3
            r_end = int(rng.integers(0, R_MAX + 1))
            pos = np.r_[0, np.sort(rng.integers(0, 3, L - 1))]
            l0, l1 = int(pos[1]), int(pos[-1])
            ll_ref, marg_ref = brute_force(dframe, r2, r_end, 0.9, TL, 0.002, pos, l0, l1)
            st = _OneTrack(dframe, r2, r_end)
            lv = StepLevels(pos, np.array([l0]), np.array([l1]))
            ll = track_loglik(st, TL, np.array([0.9]), 0.002, p_floor=0.0, levels=lv)
            gam = np.zeros((L, N))
            accumulate_posterior(st, TL, np.array([0.9]), np.array([1.0]), 0.002, gam,
                                 p_floor=0.0, levels=lv)
            self.assertAlmostEqual(ll[0], ll_ref, delta=1e-10)
            self.assertLess(np.abs(gam - marg_ref).max(), 1e-10)
            # a lower LPS level changes the likelihood
            ll1 = track_loglik(st, TL, np.array([0.9]), 0.002, p_floor=0.0)
            self.assertNotAlmostEqual(ll[0], ll1[0], places=6)

    def test_levels_out_of_range(self):
        TL = build_leveled_tables(3, 0.08, 0.15, ladder(0.4, 3, 0.25), 1.0, 7, 0.05,
                                  np.array([1.0, 0.5]))
        st = _OneTrack(np.array([0, 1, 1]), np.array([0.0, 0.3, 0.3]), 0)
        with self.assertRaises(ValueError):
            track_loglik(st, TL, np.array([1.0]), 0.0,
                         levels=StepLevels(np.array([0, 1, 2]), np.array([0]), np.array([2])))


def _tracks(rows):
    return pd.DataFrame(rows, columns=["track_id", "frame", "x_um", "y_um", "bonds"])


class TestBondLoad(unittest.TestCase):
    def test_integral_with_gaps(self):
        # track 1: frames 2,3,6 with k = 1,2,4 (frames 4,5 missing → filled with (2+4)/2 = 3)
        # track 2: frames 5..9 with k = 1
        rows = [(1, 2, 0, 0, 1), (1, 3, 0, 0, 2), (1, 6, 0, 0, 4)]
        rows += [(2, f, 0, 0, 1) for f in range(5, 10)]
        st = steps_from_tracks(_tracks(rows), dt_s=0.5, n_frames=12, label_fraction=0.5)
        load = bond_load(st, st.bonds.astype(float))
        expect = np.zeros(12)
        expect[[2, 3, 4, 5, 6]] += [1, 2, 3, 3, 4]
        expect[5:10] += 1
        self.assertTrue(np.allclose(load.B_all, expect / 0.5))
        self.assertAlmostEqual(load.A_total, expect.sum() / 0.5 * 0.5)
        self.assertAlmostEqual(float(load.A_at(np.array([0.0]))[0]), 0.0)

    def test_time_bins(self):
        rows = [(1, f, 0, 0, 1) for f in range(1, 10)] + [(2, f, 0, 0, 1) for f in (50, 52, 99)]
        st = steps_from_tracks(_tracks(rows), dt_s=1.0, n_frames=100, label_fraction=1.0)
        tb = time_bins(st, 10)
        self.assertEqual(tb.pos_bin[st.track_start[1] + 1], 5)   # step 50→52, mid 51 s
        self.assertEqual(tb.pos_bin[-1], 7)                      # step 52→99, mid 75.5 s
        self.assertEqual(list(tb.start_bin), [0, 4])             # landing at 49.5 s → bin 4
        self.assertEqual(list(tb.end_bin), [0, 9])               # 99.5 s → last bin


class TestLandingClock(unittest.TestCase):
    def test_landing_profile_recovers_c_end(self):
        """Landings thinned by a known c(t) = 1 − κA(t) with A linear: the profile peaks near
        the true c_end and is 0 at c_end = 1 by construction."""
        rng = np.random.default_rng(2)
        nf, dt = 3600, 1.0
        c_end_true = 0.6
        t = np.sort(rng.uniform(0, nf * dt, 20000))
        c_true = 1 - (1 - c_end_true) * t / (nf * dt)      # A(t) ∝ t
        land = t[rng.uniform(size=t.size) < c_true]
        frames = np.ceil(land / dt).astype(int)
        frames = frames[(frames >= 1) & (frames < nf - 10)]
        rows = [(i, f, 0.0, 0.0, 1) for i, f in enumerate(frames)]
        st = steps_from_tracks(_tracks(rows), dt_s=dt, n_frames=nf, label_fraction=1.0)
        load = bond_load(st, np.ones(st.n_positions))
        load.B_all[:] = 1.0                                    # A(t) = t exactly
        load.A_end_s[:] = (np.arange(nf) + 1.0) * dt
        grid = np.array([1.0, 0.9, 0.8, 0.7, 0.65, 0.6, 0.55, 0.5, 0.4])
        ll = landing_loglik(st, load, grid)
        self.assertAlmostEqual(ll[0], 0.0, places=9)
        r = read_profile(grid, ll)
        self.assertLess(abs(r["c_hat"] - c_end_true), 0.05)
        self.assertGreater(r["drop_at_1"], 50)
        self.assertTrue(r["c_lo"] < c_end_true < r["c_hi"])

    def test_c_of_t(self):
        self.assertTrue(np.allclose(c_of_t(0.0, np.array([0, 1e9])), 1.0))
        self.assertEqual(float(c_of_t(1.0, np.array([10.0]))[0]), 0.02)
        rows = [(1, f, 0, 0, 2) for f in range(1, 11)]
        st = steps_from_tracks(_tracks(rows), dt_s=1.0, n_frames=11, label_fraction=1.0)
        load = bond_load(st, st.bonds.astype(float))
        k = kappa_from_c_end(0.75, load)
        self.assertAlmostEqual(float(c_of_t(k, np.array([load.A_total]))[0]), 0.75)


class TestDriftTerm(unittest.TestCase):
    def _movie(self):
        rng = np.random.default_rng(7)
        rows = []
        for tid in range(12):
            f0 = int(rng.integers(1, 300))
            xy = np.cumsum(rng.normal(0, 0.3, (40, 2)), axis=0)
            rows += [(tid, f0 + i, xy[i, 0], xy[i, 1], 1) for i in range(40) if f0 + i < 400]
        return steps_from_tracks(_tracks(rows), dt_s=1.0, n_frames=400, label_fraction=1.0)

    def test_zero_drift_equals_no_drift(self):
        """With β = 0 the drift-enabled clock (one level per bin) gives the same per-track
        likelihood as the plain clock (one level per distinct c)."""
        from bondkin.depletion import _DepletedMovie
        st = self._movie()
        bins = time_bins(st, 6)
        c = np.array([1.0, 1.0, 0.9, 0.9, 0.8, 0.7])
        theta = np.log([0.01, 0.012, 0.2])
        x = np.zeros(st.n_tracks)
        out = []
        for drift in (False, True):
            m = _DepletedMovie(st, 6, 0.25, 1e-3, 0.02, bins, 3, 0.18, 3, 0.145, drift)
            m.set_c(c)
            th = np.r_[theta, 0.0] if drift else theta
            out.append(m.ll(th, x))
        np.testing.assert_allclose(out[0], out[1], rtol=0, atol=1e-9)

    def test_drift_scales_mobility(self):
        """β multiplies the mobility of time bin i by 1 + β·x_i, x_i = (t_i − T/2)/T, for
        every multiplier node, and leaves the transition probabilities alone."""
        from bondkin.depletion import _DepletedMovie
        st = self._movie()
        bins = time_bins(st, 6)
        theta = np.log([0.01, 0.012, 0.2])
        m = _DepletedMovie(st, 6, 0.25, 1e-3, 0.02, bins, 3, 0.18, 1, 0.0, True)
        m.set_c(np.ones(6))
        beta = 0.4
        a, b = m.tables(np.r_[theta, beta]), m.tables(np.r_[theta, 0.0])
        g = np.tile(1.0 + beta * m.drift_x, 3)
        self.assertGreater(np.ptp(g), 0.3)
        np.testing.assert_allclose(a.Dbar, b.Dbar * g[:, None, None, None], rtol=1e-12)
        np.testing.assert_array_equal(a.P, b.P)


if __name__ == "__main__":
    unittest.main()
