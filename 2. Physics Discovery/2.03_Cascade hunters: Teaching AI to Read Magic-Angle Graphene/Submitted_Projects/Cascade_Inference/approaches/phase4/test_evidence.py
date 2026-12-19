"""Tests of signs, bookkeeping, incomplete evidence and disclosure-only conversions."""
import unittest
from copy import deepcopy

from .evidence import check_panel, gate_location, losses, shared_losses
from .figures import signed_ridge
from .tables import f, run_text, table


def example():
    items = [dict(point=[i, 8, .7], rho=.8 - .002 * i) for i in range(86)]
    row = dict(**items[0], bands=[.2, .2, .4], material=items, competitive=[5, 15],
               second=dict(**items[1], bands=[.2, .2, .398]))
    sample = dict(t=[.1, .2], ridge=[2., -5.], n=2, pin={"4": dict(fraction=.5)})
    physical = {"primary": {"model": {"holes": sample}, "observed": {"holes": deepcopy(sample)}}}
    return dict(matching=dict(primary=row, variants={}, physical=physical))


class ReviewChecks(unittest.TestCase):
    def test_joins(self):
        a = example()["matching"]["primary"]
        b = deepcopy(a)
        b["material"].reverse()
        self.assertEqual(len(shared_losses(a, b)), 86)
        b["material"].pop(0)
        with self.assertRaises(ValueError):
            shared_losses(a, b)
        a["material"].append(a["material"][0])
        with self.assertRaises(ValueError):
            losses(a)

    def test_physical_sign(self):
        x, y = signed_ridge({"t": [.1, .2], "ridge": [12., -7.]}, -1)
        self.assertEqual(x.tolist(), [-.1, -.2])
        self.assertEqual(y.tolist(), [-12., 7.])
        panel = dict(a=2., b=-.2, matching=dict(factor=10, primary=dict(eta=[4., 7., -.2])))
        gate, ticks = gate_location(-2., panel)
        self.assertAlmostEqual(gate, -1.08)
        self.assertAlmostEqual(ticks, -.44)

    def test_inconsistent_quantities(self):
        row = example()
        gaps = [.009, .029]
        check_panel(row, gaps)
        row["matching"]["primary"]["bands"][-1] = 0.
        with self.assertRaises(ValueError):
            check_panel(row, gaps)
        row = example()
        row["matching"]["physical"]["primary"]["observed"]["holes"]["ridge"] = [2., 3.]
        with self.assertRaises(ValueError):
            check_panel(row, gaps)

    def test_export_missing(self):
        self.assertEqual(f(None), "—")
        run = dict(start=.7, end=1., left_censored=False, right_censored=True)
        self.assertEqual(run_text(dict(pin={"4": dict(runs=[run])})), "0.70–1.00*")
        with self.assertRaises(ValueError):
            table([], ["unit"], [[1., 2.]])
