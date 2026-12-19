"""Checks of bondkin.explorer on a small simulated movie (the array path: no stored outputs).

    scripts/py -m unittest tests.test_explorer -v

Seed: 1. The payload must describe the tracks it was asked for, the page must carry it unchanged
(plain JSON, no NaN), and the notebook output must be that page inside an ``<iframe srcdoc>``.
The explorer of stored movies (``explorer.show``) needs the pipeline's outputs, which a clean
clone does not have: it is exercised by ``scripts/make_explorer.py`` and the notebooks.
"""

from __future__ import annotations

import html
import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np

from bondkin import explorer
from bondkin.fit import fit_at, posterior_movie
from bondkin.ladder import ladder
from bondkin.prep import steps_from_tracks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simtools import simulate_movie  # noqa: E402

SEED = 1


def page_data(page: str) -> dict:
    """The payload embedded in a rendered page."""
    return json.loads(re.search(r"^const DATA = (.*);$", page, re.M).group(1))


class TestExplorer(unittest.TestCase):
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
        cls.k_mode = cls.gamma.argmax(1) + 1

    def test_pick_tracks(self):
        st = self.st
        idx = explorer.pick_tracks(st, self.k_mode, n_tracks=4, min_pos=30, max_pos=300)
        self.assertEqual(len(idx), 4)
        self.assertTrue(all(30 <= st.n_pos[j] <= 300 for j in idx))
        self.assertEqual(idx, sorted(idx, key=lambda j: st.track_ids[j]))
        span = np.array([np.ptp(self.k_mode[st.track_slice(j)]) for j in range(st.n_tracks)])
        ok = (st.n_pos >= 30) & (st.n_pos <= 300)
        rest = np.setdiff1d(np.flatnonzero(ok), idx)
        self.assertGreaterEqual(span[idx].min(), span[rest].max())
        # no track of the requested length: every track is a candidate
        self.assertEqual(len(explorer.pick_tracks(st, self.k_mode, 3, 10**6, 10**7)), 3)

    def test_movie_payload(self):
        st, g = self.st, self.gamma
        m = explorer.movie_payload(st, g, n_tracks=3)
        self.assertEqual((m["n_sites"], len(m["tracks"])), (self.N, 3))
        self.assertIsNone(m["clock"])
        self.assertIsNone(m["answers"])
        self.assertEqual(len(m["colors"]), self.N)
        self.assertIn(f"{st.n_tracks} tracks", m["facts"])
        self.assertIn(f"{float((self.k_mode == st.bonds).mean()):.3f}", m["note"])
        json.dumps(m, allow_nan=False)                     # plain JSON, no NaN

    def test_track_payload(self):
        st, g = self.st, self.gamma
        j = int(np.argmax(st.n_pos))
        tid = int(st.track_ids[j])
        tr = explorer.movie_payload(st, g, track_ids=[tid])["tracks"][0]
        sl = st.track_slice(j)
        n = int(st.n_pos[j])
        self.assertTrue(tr["label"].startswith(f"track {tid} ({n} positions"))
        for key in ("t", "x", "y", "step", "k", "p", "kmean", "truth"):
            self.assertEqual(len(tr[key]), n, key)
        self.assertEqual(tr["k"], self.k_mode[sl].tolist())
        self.assertEqual(tr["truth"], st.bonds[sl].tolist())
        self.assertAlmostEqual(tr["share_exact"], float((self.k_mode[sl] == st.bonds[sl]).mean()),
                               places=3)
        # times from the frame column and the movie's dt (gaps make them uneven), steps in µm
        np.testing.assert_allclose(tr["t"], (st.frame[sl] - st.frame[sl][0]) * st.dt_s, atol=0.006)
        self.assertIsNone(tr["step"][0])
        np.testing.assert_allclose(tr["step"][1:], np.hypot(np.diff(st.x_um[sl]),
                                                            np.diff(st.y_um[sl])), atol=6e-4)
        # P(k | track): one row per k up to one above the largest k of the track, columns = time
        P = np.array(tr["P"])
        k_top = min(self.N, max(self.k_mode[sl].max(), st.bonds[sl].max()) + 1)
        self.assertEqual(P.shape, (k_top, n))
        np.testing.assert_allclose(P.T, g[sl, :k_top], atol=6e-4)
        with self.assertRaises(KeyError):
            explorer.movie_payload(st, g, track_ids=[10**9])
        with self.assertRaises(ValueError):
            explorer.movie_payload(st, g[:-1])

    def test_page_and_notebook_output(self):
        ex = explorer.show_posterior(self.st, self.gamma, n_tracks=2, label="simulated movie")
        self.assertEqual((len(ex.movies), ex.n_tracks), (1, 2))
        page = ex.html()
        self.assertTrue(page.startswith("<!DOCTYPE html>"))
        for mark in ("<!--__PLOTLY__-->", "/*__DATA__*/null"):
            self.assertNotIn(mark, page)
        self.assertIn("<body>", page)
        self.assertIn("cdn.plot.ly/plotly-", page)
        self.assertEqual(page_data(page), ex.payload)
        self.assertEqual(page_data(page)["movies"][0]["label"], "simulated movie")

        out = ex._repr_html_()
        srcdoc = re.fullmatch(r'<iframe srcdoc="([^"]*)" [^>]*>[^<]*</iframe>', out)
        self.assertIsNotNone(srcdoc)
        embedded = html.unescape(srcdoc.group(1))
        self.assertIn('<body class="embed">', embedded)
        self.assertEqual(page_data(embedded), ex.payload)
        self.assertEqual(embedded.replace('<body class="embed">', "<body>"), page)

    def test_no_movie(self):
        with self.assertRaises(ValueError):
            explorer.Explorer([])


if __name__ == "__main__":
    unittest.main()
