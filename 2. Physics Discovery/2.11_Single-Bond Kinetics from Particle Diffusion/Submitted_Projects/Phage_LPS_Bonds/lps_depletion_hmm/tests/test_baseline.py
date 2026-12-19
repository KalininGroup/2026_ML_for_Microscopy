"""Checks of the WP1 baseline: ladder snapping, the windowed D and rate recovery by flux balance.

    scripts/py -m unittest tests.test_baseline -v

Seed 1 (simulated checks in tests).
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from bondkin.baseline import balance_rates, count_rates, windowed_d
from bondkin.ladder import ladder, snap_to_ladder
from bondkin.prep import steps_from_tracks

SEED = 1


def simulate_chain(n_particles: int, n_sites: int, kon: float, kloss: float, dt_s: float,
                   n_frames: int, rng: np.random.Generator) -> pd.DataFrame:
    """Birth–death chain with killing at k = 0, landing at k = 1 uniformly in time, sampled at
    frames; positions are dummies (only the bond path matters). Tracks < 5 positions dropped."""
    rows = []
    T_end = (n_frames - 1) * dt_s
    for pid in range(n_particles):
        t = rng.uniform(0.5 * dt_s, 0.8 * T_end)
        k = 1
        times, states = [t], [1]
        while k > 0 and t < T_end:
            up, down = kon * (n_sites - k), kloss * k
            t += rng.exponential(1.0 / (up + down))
            k += 1 if rng.random() < up / (up + down) else -1
            times.append(t)
            states.append(k)
        times, states = np.array(times), np.array(states)
        f0 = int(np.ceil(times[0] / dt_s))
        f1 = min(int(np.floor(times[-1] / dt_s)) if states[-1] == 0 else n_frames - 1, n_frames - 1)
        frames = np.arange(f0, f1 + 1)
        if frames.size < 5:
            continue
        idx = np.searchsorted(times, frames * dt_s, side="right") - 1
        kk = states[idx]
        keep = kk > 0
        rows.append(pd.DataFrame({"track_id": pid, "frame": frames[keep], "x_um": 0.0,
                                  "y_um": 0.0, "bonds": kk[keep]}))
    return pd.concat(rows, ignore_index=True)


class TestLadder(unittest.TestCase):
    def test_levels_and_snapping(self):
        D = ladder(0.5, 6, 0.25)
        np.testing.assert_allclose(D, 0.5 / (np.arange(1, 7) + 0.25))
        np.testing.assert_array_equal(snap_to_ladder(D, D), np.arange(1, 7))
        # just above / below the geometric midpoint between levels 2 and 3
        mid = np.sqrt(D[1] * D[2])
        np.testing.assert_array_equal(snap_to_ladder(np.array([mid * 1.001, mid * 0.999]), D), [2, 3])
        np.testing.assert_array_equal(snap_to_ladder(np.array([10.0, 1e-6, -0.1, np.nan]), D),
                                      [1, 6, 6, 6])


class TestWindowedD(unittest.TestCase):
    def test_constant_d_with_gaps(self):
        rng = np.random.default_rng(SEED)
        D, dt, n = 0.4, 1.0, 4000
        frames = np.arange(1, n + 1)
        keep = rng.random(n) > 0.05
        keep[[0, -1]] = True
        xy = np.cumsum(rng.normal(0, np.sqrt(2 * D * dt), size=(n, 2)), axis=0)
        df = pd.DataFrame({"track_id": 0, "frame": frames[keep], "x_um": xy[keep, 0],
                           "y_um": xy[keep, 1]})
        st = steps_from_tracks(df, dt_s=dt, n_frames=n + 2)
        Dw = windowed_d(st, 0.0, 10)
        self.assertLess(abs(np.mean(Dw) / D - 1), 0.03)
        # a window of ±10 frames holds about 20 steps: relative sd near 1/sqrt(20)
        self.assertLess(np.std(Dw) / D, 0.35)

    def test_window_stays_in_track(self):
        df = pd.DataFrame({"track_id": [0] * 5 + [1] * 5, "frame": list(range(1, 6)) * 2,
                           "x_um": [0, 1, 2, 3, 4] + [0, 0, 0, 0, 0.0], "y_um": 0.0})
        st = steps_from_tracks(df, dt_s=1.0, n_frames=10)
        Dw = windowed_d(st, 0.0, 10)
        np.testing.assert_allclose(Dw[:5], 0.25)   # r² = 1 per 1-s step: D = 1 / 4
        np.testing.assert_allclose(Dw[5:], 0.0)


class TestBalanceRates(unittest.TestCase):
    def test_recovery_on_true_paths(self):
        rng = np.random.default_rng(SEED)
        kon, kloss, N = 0.012, 0.015, 6
        df = simulate_chain(3000, N, kon, kloss, 1.0, 3600, rng)
        st = steps_from_tracks(df, dt_s=1.0, n_frames=3600)
        r = balance_rates(st, st.bonds, N)
        self.assertLess(abs(r.kon_per_s / kon - 1), 0.08, r)
        self.assertLess(abs(r.kloss_per_s / kloss - 1), 0.08, r)
        c = count_rates(st, st.bonds, N)
        self.assertLess(abs(c.kon_per_s / kon - 1), 0.08, c)
        self.assertLess(abs(c.kloss_per_s / kloss - 1), 0.08, c)


if __name__ == "__main__":
    unittest.main()
