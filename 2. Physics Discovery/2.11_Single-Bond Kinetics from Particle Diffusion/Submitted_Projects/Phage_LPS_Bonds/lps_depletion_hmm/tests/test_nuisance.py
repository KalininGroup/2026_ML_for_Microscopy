"""Recovery checks of bondkin.nuisance on simulated tracks with known σ², p_gap and D.

    scripts/py -m unittest tests.test_nuisance -v

Seed 1 (the plan's seed for simulated checks in tests).
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from bondkin.nuisance import estimate_nuisance
from bondkin.prep import steps_from_tracks

SEED = 1


def simulate_tracks(
    n_tracks: int, n_frames_track: int, D_um2_s: float, dt_s: float, sigma2_um2: float,
    p_gap: float, rng: np.random.Generator,
) -> pd.DataFrame:
    """Free 2D diffusion at constant D plus white noise; interior frames dropped with p_gap."""
    rows = []
    for tid in range(n_tracks):
        start = 1 + int(rng.integers(0, 50))
        steps = rng.normal(0.0, np.sqrt(2 * D_um2_s * dt_s), size=(n_frames_track, 2))
        steps[0] = 0.0
        path = np.cumsum(steps, axis=0) + rng.uniform(0, 100, size=2)
        obs = path + rng.normal(0.0, np.sqrt(sigma2_um2), size=path.shape)
        keep = rng.random(n_frames_track) >= p_gap
        keep[0] = keep[-1] = True
        frames = start + np.arange(n_frames_track)
        rows.append(pd.DataFrame({"track_id": tid, "frame": frames[keep],
                                  "x_um": obs[keep, 0], "y_um": obs[keep, 1]}))
    return pd.concat(rows, ignore_index=True)


class TestNuisanceRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(SEED)
        cls.D, cls.dt, cls.sig2, cls.pg = 0.3, 0.2, 0.004, 0.03
        df = simulate_tracks(300, 1000, cls.D, cls.dt, cls.sig2, cls.pg, rng)
        cls.steps = steps_from_tracks(df, dt_s=cls.dt, n_frames=2000)
        cls.nu = estimate_nuisance(cls.steps)

    def test_sigma2(self):
        nu = self.nu
        self.assertLess(abs(nu.sigma2_raw_um2 - self.sig2), 4 * nu.sigma2_se_um2)
        self.assertLess(nu.sigma2_se_um2, 0.0005)

    def test_p_gap(self):
        nu = self.nu
        se = np.sqrt(self.pg * (1 - self.pg) / nu.n_interior_frames)
        self.assertLess(abs(nu.p_gap - self.pg), 4 * se)
        self.assertGreater(nu.max_dframe, 1)

    def test_first_step_d(self):
        nu = self.nu
        self.assertEqual(nu.n_first_steps, 300)
        self.assertLess(abs(nu.D_first_um2_s - self.D), 4 * nu.D_first_se_um2_s)
        # noise correction removes σ²/Δt from the raw value
        self.assertGreater(nu.D_first_raw_um2_s, nu.D_first_um2_s)

    def test_no_noise_no_gaps(self):
        rng = np.random.default_rng(SEED)
        df = simulate_tracks(50, 100, 0.5, 1.0, 0.0, 0.0, rng)
        nu = estimate_nuisance(steps_from_tracks(df, dt_s=1.0, n_frames=200))
        self.assertEqual(nu.n_missing_frames, 0)
        self.assertEqual(nu.p_gap, 0.0)
        self.assertEqual(nu.share_gap_steps, 0.0)
        self.assertLess(abs(nu.sigma2_raw_um2), 4 * nu.sigma2_se_um2)


if __name__ == "__main__":
    unittest.main()
