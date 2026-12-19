"""Recovery test of the per-movie HMM fit (bondkin.fit) on a simulated movie with known truth.

    scripts/py -m unittest tests.test_fit -v

Seed: 1. The simulator (tests/simtools.py) has the M1 ingredients the fit models (chain with
killing, ladder k + δ, lognormal particle scale, noise, gaps, landing at k = 1, censoring) and
none it does not (no rate spread, no depletion, no drift).
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from bondkin.fit import decode_movie, fit_movie, initial_guess
from bondkin.ladder import ladder
from bondkin.nuisance import estimate_nuisance
from bondkin.prep import steps_from_tracks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simtools import simulate_movie  # noqa: E402

SEED = 1


class TestFit(unittest.TestCase):
    def test_recovery(self):
        rng = np.random.default_rng(SEED)
        N, dt, nf, delta, tau = 6, 1.0, 2400, 0.25, 0.13
        kon, kloss, D = 0.015, 0.012, 0.5
        tracks, truth = simulate_movie(n_particles=400, n_sites=N, kon=kon, kloss=kloss,
                                       levels=ladder(D, N, delta), dt_s=dt, n_frames=nf, rng=rng,
                                       tau_s=tau, sigma2_um2=5e-4, p_gap=0.02)
        st = steps_from_tracks(tracks, dt_s=dt, n_frames=nf)
        nu = estimate_nuisance(st)
        init = initial_guess(st, N, delta, nu.sigma2_um2, nu.p_gap, nu.D_first_um2_s, 10, 0.81)
        f = fit_movie(st, N, delta, nu.sigma2_um2, nu.p_gap, tau, init)
        self.assertTrue(f.converged, f.rounds)
        for name, est, true, se in (("kon", f.kon_per_s, kon, f.se_log_kon),
                                    ("kloss", f.kloss_per_s, kloss, f.se_log_kloss),
                                    ("D_anchor", f.D_anchor_um2_s, D, f.se_log_D_anchor)):
            with self.subTest(name=name):
                z = np.log(est / true) / se
                self.assertLess(abs(z), 3.5, f"{name}: {est:.5f} vs {true} (z = {z:.2f})")
        # per-track scale estimates follow the simulated ones
        s_true = truth.set_index("track_id").loc[st.track_ids, "s"].to_numpy()
        self.assertGreater(np.corrcoef(f.x_hat, np.log(s_true))[0, 1], 0.6)
        # bonds: the fitted parameters decode as well as the true ones (oracle), within 0.01
        k, p_mode, _ = decode_movie(st, f, n_nodes=3)
        oracle = replace(f, kon_per_s=kon, kloss_per_s=kloss, D_anchor_um2_s=D)
        k_or, _, _ = decode_movie(st, oracle, n_nodes=3)
        share, share_or = np.mean(k == st.bonds), np.mean(k_or == st.bonds)
        print(f"recovery: kon {f.kon_per_s:.5f} kloss {f.kloss_per_s:.5f} D {f.D_anchor_um2_s:.4f};"
              f" share exact {share:.4f} (oracle {share_or:.4f})")
        self.assertGreater(share, share_or - 0.01)
        self.assertTrue(np.all((p_mode > 0) & (p_mode <= 1 + 1e-9)))


if __name__ == "__main__":
    unittest.main()
