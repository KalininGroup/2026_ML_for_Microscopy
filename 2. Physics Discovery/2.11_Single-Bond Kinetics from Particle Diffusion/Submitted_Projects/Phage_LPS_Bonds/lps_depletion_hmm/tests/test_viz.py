"""Checks of bondkin.viz and of bondkin.fit.posterior_movie on a small simulated movie.

    scripts/py -m unittest tests.test_viz -v

Seed: 1. Only the functions that take arrays are drawn here (the figures F1–F15 read stored
results, which a clean clone does not have). The posterior of k must be a distribution at every
position and its summary must be what decode_movie returns.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bondkin import viz
from bondkin.fit import decode_movie, fit_at, posterior_movie
from bondkin.ladder import ladder
from bondkin.prep import steps_from_tracks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simtools import simulate_movie  # noqa: E402

SEED = 1
PNG = b"\x89PNG\r\n\x1a\n"


class TestViz(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(SEED)
        cls.N, dt, nf, delta, tau = 6, 1.0, 900, 0.25, 0.13
        kon, kloss, D = 0.015, 0.012, 0.5
        tracks, _ = simulate_movie(n_particles=80, n_sites=cls.N, kon=kon, kloss=kloss,
                                   levels=ladder(D, cls.N, delta), dt_s=dt, n_frames=nf, rng=rng,
                                   tau_s=tau, sigma2_um2=5e-4, p_gap=0.02)
        cls.st = steps_from_tracks(tracks, dt_s=dt, n_frames=nf)
        cls.fit = fit_at(cls.st, cls.N, delta, 5e-4, 0.02, tau, kon, kloss, D)
        cls.gamma = posterior_movie(cls.st, cls.fit, n_nodes=3)

    def test_posterior_is_a_distribution(self):
        g = self.gamma
        self.assertEqual(g.shape, (self.st.n_positions, self.N))
        self.assertTrue(np.all(g >= 0))
        np.testing.assert_allclose(g.sum(1), 1.0, atol=1e-8)
        k, p_mode, k_mean = decode_movie(self.st, self.fit, n_nodes=3)
        np.testing.assert_array_equal(k, g.argmax(1) + 1)
        np.testing.assert_allclose(p_mode, g.max(1))
        np.testing.assert_allclose(k_mean, g @ np.arange(1, self.N + 1))

    def test_one_movie_figures(self):
        st, g = self.st, self.gamma
        k_mode = g.argmax(1) + 1
        j = int(np.argmax(st.n_pos))
        sl = st.track_slice(j)
        t_s = (st.frame[sl] - st.frame[sl][0]) * st.dt_s
        figs = {
            "overview": viz.movie_overview(st),
            "confusion": viz.confusion(st.bonds, k_mode, self.N),
            "track": viz.track_detail(t_s, st.x_um[sl], st.y_um[sl], g[sl], st.bonds[sl], "t"),
            "track_no_truth": viz.track_detail(t_s, st.x_um[sl], st.y_um[sl], g[sl]),
            "ladder": viz.ladder_check(np.arange(1, 4), np.array([0.4, 0.22, 0.15]),
                                       np.array([900, 500, 200]), 0.5, 0.25),
            "reliability": viz.reliability(np.array([0.45, 0.7, 0.95]), np.array([0.44, 0.71, 0.9]),
                                           np.array([5000, 800, 60])),
        }
        for name, fig in figs.items():
            with self.subTest(figure=name):
                self.assertTrue(viz.to_png(fig, dpi=60).startswith(PNG))

    def test_bond_colors(self):
        from matplotlib.colors import to_rgb
        for n in (6, 10, 18):
            cols = [to_rgb(c) for c in viz.bond_colors(n)]
            self.assertEqual(len(cols), n)
            lum = [0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] for c in cols]
            self.assertTrue(np.all(np.diff(lum) < 0), "more bonds must be darker")
        self.assertEqual(viz.bond_scale_top(6, 5), 6)      # N = 6: always the whole ladder
        self.assertEqual(viz.bond_scale_top(18, 4), 6)     # never fewer than six levels
        self.assertEqual(viz.bond_scale_top(18, 10), 10)   # N = 18: up to the largest decoded k

    def test_setting_label(self):
        ref = pd.Series({"max_multivalency": 6, "rel_particle_conc": 1.0, "rel_lps_conc": 1.0,
                         "dt_s": 1.0, "noise": "standard"})
        self.assertEqual(viz.setting_label(ref), "reference settings")
        c = ref.copy()
        c["max_multivalency"], c["rel_particle_conc"], c["rel_lps_conc"] = 18, 6.0, 0.167
        c["dt_s"], c["noise"] = 0.2, "high"
        self.assertEqual(viz.setting_label(c),
                         "N = 18, 6× particles, 1/6 LPS, dt = 0.2 s, high noise")

    def test_read_md_tables(self):
        text = ("# Report\n\n| a | b |\n|---|---|\n| 1 | x |\n| 2 | y |\n\ntext\n\n"
                "| c |\n|---|\n| 3 |\n")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.md"
            p.write_text(text)
            tables = viz.read_md_tables(p)
        self.assertEqual(len(tables), 2)
        self.assertEqual(tables[0].columns.tolist(), ["a", "b"])
        self.assertEqual(tables[0]["b"].tolist(), ["x", "y"])
        self.assertEqual(tables[1]["c"].tolist(), ["3"])


if __name__ == "__main__":
    unittest.main()
