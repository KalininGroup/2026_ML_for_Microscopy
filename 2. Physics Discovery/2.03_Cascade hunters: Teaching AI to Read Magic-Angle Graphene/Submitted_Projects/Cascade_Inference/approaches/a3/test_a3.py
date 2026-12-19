"""A3 method tests: analytic toy landmarks plus permitted training draws (fitting partition indices only).

Run: .venv/bin/python -m unittest discover -s approaches/a3 -p 'test*.py' -v
"""
import contextlib
import io
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from extract import CFG, extract, mirror_ratio  # noqa: E402
from matcher import DEFAULT, Matcher  # noqa: E402

BIAS = np.linspace(-75.0, 74.6, 188)
RESETS = (1.35, 2.45, 3.40)       # true filling of resets in the toy cascade
DEPTH = 40.0                       # meV reached just before each reset
PIN = 0.35                         # pinned fraction of each cycle
P1_EXP = PIN + (CFG["pin_tol"] / DEPTH) * (1 - PIN)   # plateau ends where the descent leaves the pin_tol band


def branch(nu):
    """Toy branch energy (meV) for nu >= 0: descent to E_F, plateau 0, descent, reset to E_F, plateau, ..."""
    if nu < 0.40:
        return 30.0 * (0.40 - nu) / 0.40
    if nu < 0.75:
        return 0.0
    edges = (0.75,) + RESETS
    for k in range(len(RESETS)):
        lo, hi = edges[k], RESETS[k]
        if nu < hi:
            start = lo if k == 0 else RESETS[k - 1] + PIN * (RESETS[k] - RESETS[k - 1])
            if k > 0 and nu < start:
                return 0.0
            return -DEPTH * (nu - start) / (hi - start)
    return 0.0


def toy(gate, g0=0.0, s=9.5, c=0.0, delta=0.0, gamma=0.0, resets=True, width=2.0):
    """Map (bias, gate) with one Gaussian ridge at the mirrored toy branch, gate map g = g0 + s nu + c nu^2."""
    gate = np.asarray(gate, float)
    if abs(c) < 1e-12:
        nu = (gate - g0) / s
    else:
        nu = (-s + np.sqrt(s * s - 4 * c * (g0 - gate))) / (2 * c)
    E = np.array([branch(abs(n)) * (1 if n >= 0 else -1) for n in nu])
    if not resets:
        E = np.where(np.abs(nu) > 2.0, np.sign(nu) * -DEPTH, E)   # no second reset: deep branch persists
    E = E + delta + gamma * nu
    didv = 0.05 + np.exp(-0.5 * ((BIAS[:, None] - E[None, :]) / width) ** 2)
    return BIAS, gate, didv


class Toy(unittest.TestCase):
    fine = np.arange(-50.0, 50.0001, 0.05)

    def test_landmarks_on_nominal_toy(self):
        f = extract(*toy(self.fine))
        self.assertAlmostEqual(f["R1"], 9.5 * RESETS[0], delta=0.1)
        self.assertAlmostEqual(f["R2"], 9.5 * RESETS[1], delta=0.1)
        self.assertAlmostEqual(f["P1"], P1_EXP, delta=0.01)
        self.assertAlmostEqual(f["J1"], DEPTH, delta=1.0)

    def test_affine_gate_change(self):
        a = extract(*toy(self.fine))
        b = extract(*toy(self.fine, g0=1.1, s=10.1))
        for k in ("P1", "b0", "w0"):
            self.assertAlmostEqual(a[k], b[k], delta=0.01, msg=k)
        self.assertAlmostEqual(a["rr"], b["rr"], delta=0.005)   # offset cancels to first order after side pooling
        self.assertAlmostEqual(b["D1"] / a["D1"], 10.1 / 9.5, delta=0.01)   # absolute spacing does not cancel

    def test_common_energy_shift_and_tip_slope(self):
        a = extract(*toy(self.fine))
        b = extract(*toy(self.fine, delta=1.5))
        c = extract(*toy(self.fine, gamma=1.0))
        for k in ("J1", "J2", "de55", "de70", "de85"):
            self.assertAlmostEqual(a[k], b[k], delta=0.3, msg=k)
            self.assertAlmostEqual(a[k], c[k], delta=1.0, msg=k)
        self.assertAlmostEqual(c["dep1"] - a["dep1"], RESETS[0], delta=0.4)   # gamma * nu survives in raw energy
        self.assertAlmostEqual(a["P1"], b["P1"], delta=0.01)                   # local Fermi reference

    def test_quadratic_mirror_pair(self):
        g0, s, c = 0.9, 9.8, 0.12
        g = lambda nu: g0 + s * nu + c * nu * nu  # noqa: E731
        n1, n2 = RESETS[0], RESETS[1]
        self.assertAlmostEqual(mirror_ratio(g(n1), g(-n1), g(n2), g(-n2)), n1 / n2, places=12)
        _, info = extract(*toy(self.fine, g0=g0, s=s, c=c), details=True)
        sp, sm = info["sides"][1], info["sides"][-1]
        est = mirror_ratio(sp["R1"], -sm["R1"], sp["R2"], -sm["R2"])
        self.assertAlmostEqual(est, n1 / n2, delta=0.005)
        self.assertTrue(math.isnan(mirror_ratio(1.0, 1.0, 2.0, 2.0)))

    def test_finite_resolution(self):
        vals = [extract(*toy(np.arange(-50.0, 50.0001, 1.0) + ph)) for ph in (0.0, 0.25, 0.5, 0.75)]
        for f in vals:
            self.assertLessEqual(abs(f["R1"] - 9.5 * RESETS[0]), 0.51)
            self.assertLessEqual(abs(f["P1"] - P1_EXP), 0.1)
        self.assertLessEqual(abs(np.mean([f["P1"] for f in vals]) - P1_EXP), 0.04)

    def test_missing_branch_is_not_imputed(self):
        f = extract(*toy(self.fine, resets=False))
        self.assertTrue(np.isfinite(f["R1"]))
        for k in ("R2", "D1", "P1", "rr", "de70", "La"):
            self.assertTrue(math.isnan(f[k]), k)
        for k in ("pinfrac", "medabsE", "Lall"):
            self.assertTrue(np.isfinite(f[k]), k)

    def test_degenerate_inputs(self):
        z = extract(BIAS, np.arange(-50.0, 50.1, 1.0), np.zeros((188, 101)))
        self.assertTrue(all(math.isnan(v) for v in z.values()))
        nan = extract(BIAS, np.arange(-50.0, 50.1, 1.0), np.full((188, 101), np.nan))
        self.assertTrue(all(math.isnan(v) for v in nan.values()))

    def test_input_order_and_readonly(self):
        b, g, d = toy(np.arange(-50.0, 50.0001, 1.0))
        a = extract(b, g, d)
        rev = extract(b[::-1].copy(), g[::-1].copy(), d[::-1, ::-1].copy())
        d2 = d.copy()
        d2.flags.writeable = False
        ro = extract(b, g, d2)
        for k in a:
            self.assertTrue(a[k] == rev[k] == ro[k] or (math.isnan(a[k]) and math.isnan(rev[k])), k)


def tiny_matcher(mu, params=None):
    rows = [dict(theta=1.00, eps=4.0, w0w1=0.8), dict(theta=1.00, eps=5.0, w0w1=0.8),
            dict(theta=1.02, eps=4.0, w0w1=0.7)]
    p = dict(families={"geometry": ["P1"], "energy": ["J1"]}, fallback={"geometry": "pinfrac", "energy": "medabsE"},
             bias={}, scale={"P1": 0.02, "J1": 0.5, "pinfrac": 0.01, "medabsE": 0.5})
    p.update(params or {})
    return Matcher(rows, np.asarray(mu, float), ["P1", "J1", "pinfrac", "medabsE"], p)


class MatchRules(unittest.TestCase):
    def test_deterministic_tie(self):
        m = tiny_matcher([[0.3, 30, 0.4, 10], [0.3, 30, 0.4, 10], [0.3, 30, 0.4, 10]])
        p, best, _, _ = m.select(dict(P1=0.3, J1=30.0, pinfrac=0.4, medabsE=10.0))
        self.assertEqual((p, best), ((1.00, 4.0, 0.8), 0))

    def test_common_coordinates_and_fallback(self):
        # Template 2 lacks P1 -> P1 is never used for anyone; geometry falls back to pinfrac.
        m = tiny_matcher([[0.30, 30, 0.40, 10], [0.31, 40, 0.40, 10], [np.nan, 30, 0.50, 10]])
        p, best, J, fell = m.select(dict(P1=0.30, J1=30.0, pinfrac=0.5, medabsE=10.0))
        self.assertEqual(fell, ["geometry"])
        self.assertIn(("geometry", "pinfrac"), J)
        self.assertEqual(best, 2)

    def test_missing_query_family_uses_fallback_and_never_missingness(self):
        m = tiny_matcher([[0.30, 30, 0.40, 10], [0.31, 40, 0.45, 12], [0.20, 30, 0.50, 10]])
        p, best, J, fell = m.select(dict(P1=float("nan"), J1=float("nan"), pinfrac=0.45, medabsE=12.0))
        self.assertEqual(sorted(fell), ["energy", "geometry"])
        self.assertEqual(best, 1)

    def test_all_missing_returns_default(self):
        m = tiny_matcher([[0.30, 30, 0.40, 10], [0.31, 40, 0.45, 12], [0.20, 30, 0.50, 10]])
        p, best, J, fell = m.select(dict.fromkeys(("P1", "J1", "pinfrac", "medabsE"), float("nan")))
        self.assertEqual((p, best, J), (DEFAULT, None, []))

    def test_mahalanobis_finite(self):
        m = tiny_matcher([[0.30, 30, 0.40, 10], [0.31, 40, 0.45, 12], [0.20, 30, 0.50, 10]],
                         dict(distance="mahalanobis", shrink=0.3, clip=4.0,
                              corr_names=["P1", "J1", "pinfrac", "medabsE"], corr=np.eye(4).tolist()))
        p, best, _, _ = m.select(dict(P1=0.30, J1=31.0, pinfrac=0.4, medabsE=10.0))
        self.assertEqual(best, 0)


class Worker(unittest.TestCase):
    """Build the locked core config once; replay training draws (fitting partition) forwards and reversed."""

    @classmethod
    def setUpClass(cls):
        root = HERE.parents[1]
        sys.path.insert(0, str(root))
        from method import build
        from src.synthetic import training
        cls.config = json.loads((root / "configs" / "a3" / "core.json").read_text())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cls.predict = staticmethod(build(cls.config["params"], cls.config["seed"], {}))
        cls.build_stdout = out.getvalue()
        cls.samples = []
        for i in range(6):
            s, _ = training(i)
            for k in s:
                s[k] = np.asarray(s[k])
                s[k].flags.writeable = False
            cls.samples.append(s)

    def test_quiet_finite_repeatable_order_independent(self):
        self.assertEqual(self.build_stdout, "")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            fwd = [self.predict(s) for s in self.samples]
            rev = [self.predict(s) for s in reversed(self.samples)][::-1]
            again = [self.predict(s) for s in self.samples]
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(fwd, rev)
        self.assertEqual(fwd, again)
        for p in fwd:
            self.assertEqual(set(p), {"theta", "eps", "w0w1"})
            self.assertTrue(all(type(v) is float and math.isfinite(v) for v in p.values()))

    def test_degenerate_map_gets_finite_default(self):
        s = dict(self.samples[0])
        s["didv"] = np.zeros_like(s["didv"])
        p = self.predict(s)
        self.assertEqual((p["theta"], p["eps"], p["w0w1"]), DEFAULT)


if __name__ == "__main__":
    unittest.main()
