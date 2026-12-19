"""Checks of bondkin.emission: exact likelihood pieces and recovery of the ladder and the scale
prior on simulated movies with known truth.

    scripts/py -m unittest tests.test_emission -v

Seeds: 1 (simulation), as in the plan for simulated checks in tests.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

from bondkin.emission import (
    fit_emission, track_components, track_loglik, type_table, scale_posterior,
)
from bondkin.ladder import LAWS, ladder
from bondkin.nuisance import estimate_nuisance
from bondkin.prep import steps_from_tracks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simtools import simulate_movie  # noqa: E402

SEED = 1
N, DT, NF = 6, 1.0, 3600
D_ANCHOR, DELTA, TAU, SIG2 = 0.5, 0.25, 0.13, 0.0005


class TestEmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(SEED)
        cls.tracks, cls.truth = simulate_movie(
            n_particles=700, n_sites=N, kon=0.012, kloss=0.012, levels=ladder(D_ANCHOR, N, DELTA),
            dt_s=DT, n_frames=NF, rng=rng, tau_s=TAU, sigma2_um2=SIG2, p_gap=0.02)
        cls.steps = steps_from_tracks(cls.tracks, dt_s=DT, n_frames=NF)
        cls.sig2 = estimate_nuisance(cls.steps).sigma2_um2
        cls.table = type_table(cls.steps, cls.steps.bonds, N, cls.sig2)

    def test_table_accounts_for_every_step(self):
        t, st = self.table, self.steps
        i = np.flatnonzero(st.is_step)
        dk = np.abs(st.bonds[i] - st.bonds[i - 1])
        self.assertEqual(t.n_steps_used, int((dk <= 1).sum()))
        self.assertEqual(t.n_steps_excluded, int((dk > 1).sum()))
        self.assertEqual(int(t.counts.sum()), t.n_steps_used)
        self.assertAlmostEqual(t.sums_r2.sum(), st.r2_um2[i][dk <= 1].sum(), places=6)

    def test_no_scale_loglik_is_the_gaussian_density(self):
        st, t = self.steps, self.table
        lev = ladder(0.45, N, 0.3)
        C, A, B = track_components(t, lev)
        total = track_loglik(C, A, B, "none", None).sum()
        i = np.flatnonzero(st.is_step)
        ka, kb = st.bonds[i - 1], st.bonds[i]
        ok = np.abs(kb - ka) <= 1
        i, ka, kb = i[ok], ka[ok], kb[ok]
        v = 2 * 0.5 * (lev[ka - 1] + lev[kb - 1]) * st.dt_step_s[i] + 2 * self.sig2
        direct = np.sum(-np.log(2 * np.pi * v) - st.r2_um2[i] / (2 * v))
        self.assertAlmostEqual(total / direct, 1.0, places=12)

    def test_grid_marginal_matches_adaptive_quadrature(self):
        from scipy.integrate import quad
        from scipy.stats import gamma, lognorm

        C, A, B = track_components(self.table, ladder(D_ANCHOR, N, DELTA))
        idx = [int(np.argmax(C)), int(np.argmin(C)), int(np.argsort(C)[len(C) // 2])]
        tau = 0.13
        vl = np.log1p(tau**2)
        dens = {
            "lognormal": lambda s: lognorm.pdf(s, np.sqrt(vl), scale=np.exp(-vl / 2)),
            "gamma": lambda s: gamma.pdf(s, 1 / tau**2, scale=tau**2),
            "uniform": lambda s: (abs(s - 1) <= np.sqrt(3) * tau) / (2 * np.sqrt(3) * tau),
        }
        for prior, p in dens.items():
            grid = track_loglik(C[idx], A[idx], B[idx], prior, tau)
            for j, i in enumerate(idx):
                s_hat = B[i] / C[i]
                peak = -C[i] * np.log(s_hat) - A[i] - B[i] / s_hat

                def f(s, i=i, peak=peak):
                    return p(s) * np.exp(-C[i] * np.log(s) - A[i] - B[i] / s - peak)

                lo, hi = (1 - np.sqrt(3) * tau, 1 + np.sqrt(3) * tau) if prior == "uniform" else (0.3, 3.0)
                val, _ = quad(f, lo, hi, points=[s_hat] if lo < s_hat < hi else None, limit=500,
                              epsabs=0, epsrel=1e-10)
                with self.subTest(prior=prior, track=int(i), steps=int(C[i])):
                    self.assertAlmostEqual(grid[j], np.log(val) + peak, delta=1e-3)

    def test_recovery_ladder_and_scale(self):
        fit = fit_emission([self.table], LAWS["k_plus_delta"], "lognormal")
        self.assertTrue(fit.converged, fit.message)
        mid = self.table.movie_id
        self.assertLess(abs(fit.D_scale[mid] / D_ANCHOR - 1), 0.03, fit)
        self.assertLess(abs(fit.shape["delta"] - DELTA), 0.05, fit)
        self.assertLess(abs(fit.tau - TAU), 0.02, fit)
        # the true law beats 1/k and the scale prior beats no scale
        f_k = fit_emission([self.table], LAWS["one_over_k"], "lognormal")
        f_none = fit_emission([self.table], LAWS["k_plus_delta"], "none")
        self.assertGreater(fit.loglik - f_k.loglik, 10)
        self.assertGreater(fit.loglik - f_none.loglik, 10)

    def test_drift_recovery(self):
        rng = np.random.default_rng(SEED + 1)
        tracks, _ = simulate_movie(
            n_particles=500, n_sites=N, kon=0.012, kloss=0.012, levels=ladder(D_ANCHOR, N, DELTA),
            dt_s=DT, n_frames=NF, rng=rng, tau_s=TAU, drift_per_h=0.10)
        st = steps_from_tracks(tracks, dt_s=DT, n_frames=NF)
        tab = type_table(st, st.bonds, N, 0.0, time_bin_s=300.0)
        f = fit_emission([tab], LAWS["k_plus_delta"], "lognormal", drift=True)
        f0 = fit_emission([tab], LAWS["k_plus_delta"], "lognormal")
        mid = tab.movie_id
        self.assertLess(abs(f.drift_per_h[mid] - 0.10), 0.03, f)
        self.assertLess(abs(f.shape["delta"] - DELTA), 0.06, f)
        self.assertGreater(f.loglik - f0.loglik, 10)

    def test_posterior_scale_tracks_truth(self):
        lev = ladder(D_ANCHOR, N, DELTA)
        C, A, B = track_components(self.table, lev)
        m, sd = scale_posterior(C, A, B, "lognormal", TAU)
        s_true = self.truth.set_index("track_id").loc[self.table.track_ids, "s"].to_numpy()
        long = C >= 200
        self.assertGreater(np.corrcoef(m[long], s_true[long])[0, 1], 0.9)
        self.assertTrue(np.all(sd > 0))


if __name__ == "__main__":
    unittest.main()
