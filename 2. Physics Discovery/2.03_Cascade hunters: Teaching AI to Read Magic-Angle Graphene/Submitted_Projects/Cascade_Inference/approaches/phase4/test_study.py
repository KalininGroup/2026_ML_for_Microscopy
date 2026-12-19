"""Fixtures for the real-data pipeline. No experimental files or official splits."""
import io
import json
from pathlib import Path
import unittest

import numpy as np

from .diagnostics import eligible, pca_rms
from .matching import Bank, diagnostics, fit, inverse, laws, ranked
from .observables import correlation, nearest, normalize, sample_energy, summarize, windows
from .run import transport
from .seal import unordered_digest

CFG = json.loads(Path("configs/phase4/study.json").read_text())


def fixture(b=75, lo=-40, hi=40):
    bias, gate = np.arange(-b, b + 1.), np.arange(lo, hi + 1.)
    return dict(bias=bias, gate=gate, didv=np.ones((len(bias), len(gate))))


class PhysicalTests(unittest.TestCase):
    def test_transport_no_identifiers(self):
        s = fixture()
        s.update(meta="canary", note="canary", current=np.full_like(s["didv"], np.nan))
        order, blob = transport({"canary": s})
        self.assertNotIn(b"canary", blob)
        self.assertEqual(order, ["canary"])
        f = io.BytesIO(blob)
        self.assertEqual(f.read(1), b"+")
        for k in ("bias", "gate", "didv"):
            np.testing.assert_array_equal(np.load(f, allow_pickle=False), s[k])
        self.assertEqual(f.read(), b"")

    def test_support(self):
        self.assertFalse(eligible(fixture(b=39)))
        self.assertEqual(set(eligible(fixture(hi=2))), {"a1", "a3"})
        self.assertIn("a4", eligible(fixture(b=60, lo=-27, hi=27)))
        self.assertNotIn("a4_small", eligible(fixture(b=60, lo=-27, hi=27)))
        self.assertNotIn("a4", eligible(fixture(b=59)))
        self.assertEqual(eligible(fixture(lo=-6, hi=6))["a4"]["gate"][-1], 60)

    def test_no_extrapolation(self):
        with self.assertRaises(ValueError):
            sample_energy(np.arange(5.), np.ones((3, 5)), np.arange(6.), 1.)
        with self.assertRaises(ValueError):
            nearest(np.arange(4.), np.array([1.4]))
        with self.assertRaises(ValueError):
            nearest(np.arange(4.), np.array([3.01]))
        self.assertEqual(nearest(np.array([-1., -.75]), np.array([-.875]))[0], 0)

    def test_full_lattice(self):
        grid = laws(CFG)
        np.testing.assert_allclose(grid[0], CFG["center"])
        x = np.arange(-24., 25.)
        nu = inverse(x, grid)
        self.assertLessEqual(abs(nu).max(), 3.7 + 1e-12)
        b, a, c = grid.T[:, :, None]
        self.assertTrue(np.all(np.diff(nu) > 0))
        self.assertLess(abs(b + nu * (a + c * nu) - x).max(), 1e-11)
        scores = np.ones((3, len(grid)))
        self.assertEqual(ranked(scores, grid, CFG)[0][0], 0)

    def test_correlations_and_known_source(self):
        rng = np.random.default_rng(80)
        nu = np.arange(-40, 41) / 10
        tables = [(nu, normalize(rng.uniform(.1, 3., size=(len(nu), 73)), 1.5)) for _ in range(3)]
        grid = laws(CFG)
        bank = Bank([(i, 0, 0) for i in range(3)], tables, grid)
        x, e = np.arange(-24., 25.), np.arange(-36., 37.)
        obs = bank.render(x, 2, 91)
        score = bank.scores(x, obs)
        for i in range(3):
            for k in (0, 4, 63, 91):
                self.assertAlmostEqual(score[i, k], correlation(obs, bank.render(x, i, k)), 11)
        win, i = fit(bank, x, obs, e, CFG, scores=score)
        self.assertEqual(i, 2)
        self.assertAlmostEqual(win["rho"], 1.)
        self.assertAlmostEqual(sum(win["bands"]), 1.)
        self.assertAlmostEqual(win["dynamic"], 1.)
        self.assertLess(win["rms"], 1e-8)
        self.assertAlmostEqual(sum(diagnostics(obs, bank.render(x, 0, 4), e)["bands"]), score[0, 4])

    def test_physics_and_censoring(self):
        t = np.arange(1, 8) / 10.
        runs = windows(t, [True, False, True, True, False, True, True])
        self.assertTrue(runs[0]["left_censored"])
        self.assertTrue(runs[2]["right_censored"])
        self.assertAlmostEqual(runs[1]["width"], .2)
        nu, e = np.arange(-30, 31) / 10., np.arange(-36., 37.)
        ridge = np.where((np.abs(nu) > .6) & (np.abs(nu) < 1.3), -18 * np.sign(nu), 0)
        image = np.exp(-((e - ridge[:, None]) / 2) ** 2)
        result = summarize(e, nu, image)
        self.assertAlmostEqual(result["mirror"], 1.)
        for name in ("holes", "electrons"):
            self.assertAlmostEqual(result[name]["landmarks"]["R1"], 1.25)
            self.assertIsNone(result[name]["landmarks"]["R2"])
            self.assertAlmostEqual(result[name]["jumps"][1]["dE"], 18.)

    def test_pca_residual(self):
        prep = dict(mu_x=np.zeros(4), sd_x=np.ones(4), proj=3 * np.eye(4)[:, :2])
        self.assertEqual(pca_rms(prep, np.array([0, 2, 0, 4.])), 2.)

    def test_seal_reordering_and_tampering(self):
        a, b = {0: [4], 1: [1]}, {0: 2, 1: 5}
        digest = unordered_digest(a, b)
        self.assertEqual(digest, unordered_digest({1: [4], 0: [1]}, {1: 2, 0: 5}))
        self.assertNotEqual(digest, unordered_digest(a, {1: 2, 0: 5}))
        with self.assertRaises(ValueError):
            unordered_digest(a, {1: 2})
