"""Tests of the digital twin (bondkin.simulate) against exact results.

    scripts/py -m unittest tests.test_simulate -v

Seeds: 1–4 (fixed per test).
"""

from __future__ import annotations

import unittest

import numpy as np

from bondkin.generator import generator_matrix
from bondkin.ladder import ladder
from bondkin.simulate import TwinParams, simulate_movie


def base(**kw) -> TwinParams:
    p = dict(n_sites=6, dt_s=1.0, n_frames=1801, kon_per_s=0.015, koff_per_s=0.006,
             kdig_per_s=0.006, D_anchor_um2_s=0.5, delta=0.25, landing_rate_per_s=0.15)
    p.update(kw)
    return TwinParams(**p)


class TestTwin(unittest.TestCase):
    def test_format_and_determinism(self):
        p = base(p_gap=0.03, label_fraction=0.7, sigma2_um2=5e-4, tau_on=0.2, tau_loss=0.15)
        a = simulate_movie(p, seed=1)
        b = simulate_movie(p, seed=1)
        self.assertTrue(a.tracks.equals(b.tracks))
        t = a.tracks
        self.assertEqual(list(t.columns), ["movie_id", "track_id", "frame", "t_s", "x_um",
                                           "y_um", "bonds"])
        self.assertGreaterEqual(int(t.frame.min()), 1)
        self.assertLessEqual(int(t.frame.max()), p.n_frames - 1)
        self.assertGreaterEqual(int(t.groupby("track_id").size().min()), 5)
        self.assertTrue((t.groupby("track_id").frame.diff().dropna() > 0).all())
        self.assertTrue(t.bonds.between(1, p.n_sites).all())
        # missed frames inside tracks at the requested rate
        span = t.groupby("track_id").frame.agg(lambda f: f.max() - f.min() + 1).sum()
        miss = 1 - len(t) / span
        self.assertAlmostEqual(miss, 0.03, delta=0.006)
        # labelled share among particles
        self.assertAlmostEqual(a.particles.labelled.mean(), 0.7, delta=0.05)

    def test_landings_and_lifetimes(self):
        """Landing count is Poisson(Λ T); without depletion or spread the mean lifetime equals
        the first-passage time e1ᵀ(−Q)⁻¹1 of the chain with killing."""
        p = base(n_sites=3, kon_per_s=0.05, koff_per_s=0.05, kdig_per_s=0.05,
                 landing_rate_per_s=1.0, tau_D=0.0)
        tw = simulate_movie(p, seed=2)
        T = (p.n_frames - 1) * p.dt_s
        n = len(tw.particles)
        self.assertLess(abs(n - T) / np.sqrt(T), 4)
        Q = generator_matrix(3, 0.05, 0.10)
        mean_life = np.linalg.solve(-Q, np.ones(3))[0]
        early = tw.particles[tw.particles.t_land_s < T / 2]
        life = (early.t_end_s - early.t_land_s).to_numpy()
        self.assertFalse(np.isnan(life).any())
        se = life.std() / np.sqrt(life.size)
        self.assertLess(abs(life.mean() - mean_life) / se, 4, (life.mean(), mean_life))

    def test_depletion_is_exact(self):
        p = base(L0=2.0e4, landing_rate_per_s=0.3, kdig_per_s=0.02)
        tw = simulate_movie(p, seed=3)
        self.assertGreater(tw.n_cleavages, 1000)
        self.assertAlmostEqual(tw.c_frames[-1], 1 - tw.n_cleavages / p.L0, places=12)
        self.assertTrue(np.all(np.diff(tw.c_frames) <= 0))
        # no depletion when kdig = 0
        tw0 = simulate_movie(base(L0=2.0e4, kdig_per_s=0.0, koff_per_s=0.012), seed=3)
        self.assertEqual(tw0.c_frames[-1], 1.0)

    def test_step_variance_by_level(self):
        """Mean r²/(4 dt) of one-frame steps at constant k equals D(k) (slow chain, no noise,
        no particle scale)."""
        p = base(kon_per_s=0.002, koff_per_s=0.001, kdig_per_s=0.001, tau_D=0.0,
                 landing_rate_per_s=0.3)
        t = simulate_movie(p, seed=4).tracks
        same = (t.track_id.diff() == 0) & (t.frame.diff() == 1) & (t.bonds.diff() == 0)
        r2 = t.x_um.diff() ** 2 + t.y_um.diff() ** 2
        lev = ladder(0.5, 6, 0.25)
        for k in range(1, 4):
            sel = same & (t.bonds == k)
            if sel.sum() < 2000:
                continue
            est = r2[sel].mean() / 4.0
            se = r2[sel].std() / 4.0 / np.sqrt(sel.sum())
            with self.subTest(k=k):
                self.assertLess(abs(est - lev[k - 1]) / se, 4, (k, est, lev[k - 1]))


if __name__ == "__main__":
    unittest.main()
