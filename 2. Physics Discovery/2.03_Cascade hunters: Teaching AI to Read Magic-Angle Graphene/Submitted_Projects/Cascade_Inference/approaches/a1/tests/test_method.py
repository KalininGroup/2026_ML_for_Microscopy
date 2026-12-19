"""Numerical and behavioral invariants, using only theory and analytic arrays."""
import json
from pathlib import Path
import unittest

from cascade_hunters.forward import Grid
import numpy as np

from approaches.a1 import method as m


def spec(name):
    return json.loads(Path(f"configs/a1/{name}.json").read_text())


def fixture(lib, i):
    grid = Grid.like("wong2020-low")
    gate = grid.gate[abs(grid.gate) <= 34]
    didv = np.zeros((len(grid.bias), len(gate)))
    j = lib.nearest((gate / 9.5)[None, None, :])[i, 0]
    didv[lib.window] = lib.columns[j, len(lib.shifts) // 2].T
    return {k: m.readonly(v) for k, v in dict(bias=grid.bias.copy(), gate=gate,
            didv=didv, current=np.zeros_like(didv)).items()}


class Geometry(unittest.TestCase):
    def test_inverse_units(self):
        nu = np.linspace(-3.7, 3.7, 101)
        for q in m.lattice((0, 1, 2), [-16, 0, 16]):
            eta = m.physical(q)
            b, a, c = eta[:3]
            np.testing.assert_allclose(m.invert(b + a*nu + c*nu**2, eta), nu, atol=1e-13)
        np.testing.assert_allclose(m.physical(np.full(5, 16)), [1.3, 10.241, .13, 1.3, 1.3])
        np.testing.assert_allclose(m.physical(np.full(5, -16)), [-1.3, 8.759, -.13, -1.3, -1.3])
        self.assertAlmostEqual(m.invert(1.0 + 8.93, np.array([1., 8.93, 0, 0, 0])), 1)
        self.assertTrue(m.supported(np.array([1., 8.93, .1, -1., 1.])))
        self.assertFalse(m.supported(m.physical([16, -16, 16, 0, 0])))
        with self.assertRaises(ValueError):
            m.invert(-1000, np.array([0, 9.5, .13, 0, 0]))
        with self.assertRaises(ValueError):
            m.invert(40, m.CENTER)

    def test_ties(self):
        labels = [(1., 5, .8), (1., 4, .8), (1., 4, .8)]
        self.assertEqual(m.winner([1]*3, [1, 3, 3], labels), 0)
        self.assertEqual(m.winner([1]*3, [1]*3, labels), 1)
        self.assertEqual(m.winner([1, 1, 2], [0, 0, 2], labels), 2)

    def test_config(self):
        for path in Path("configs/a1").glob("*.json"):
            cfg = spec(path.stem)
            self.assertEqual(cfg["params"]["fixed"], m.FIXED)
            self.assertFalse(cfg["files"])
            self.assertEqual(cfg["seed"], 31)


class Matcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = m.Library(True)
        cls.sample = fixture(cls.lib, 0)

    def test_native_lookup(self):
        queries = np.linspace(-3.7, 3.7, 301)[None, None]
        j = self.lib.nearest(queries)
        for t in range(86):
            start, stop = self.lib.right[t, 0] - 1, self.lib.right[t, -1] + 1
            expected = start + np.abs(self.lib.nu[start:stop, None] - queries[0, 0]).argmin(0)
            np.testing.assert_array_equal(j[t, 0], expected)

    def test_pearson_and_shift_sign(self):
        for energy in (False, True):
            problem = m.Match(self.lib, self.sample, energy)
            for q in ([0]*5, [13, 15, -8, -16, 16], [-10, -14, 6, 12, -12]):
                eta = m.physical(q)[None, None]
                fast = problem.scores(eta)
                self.assertTrue(np.all(np.isfinite(fast)))
                np.testing.assert_allclose(fast, problem.direct(eta), rtol=0, atol=3e-13)
                if energy:
                    _, k, f = problem.mapping(eta)
                    shift = (k + f - problem.mid) * .325
                    v = m.invert(problem.gate, eta)
                    np.testing.assert_allclose(shift, eta[..., 3, None] + eta[..., 4, None]*v,
                                               atol=2e-15)
            with self.assertRaises(ValueError):
                problem.scores(m.physical([16, -16, 16, 0, 0])[None, None])

    def test_identity_and_penalty(self):
        problem = m.Match(self.lib, self.sample, False)
        result = problem.fit(["b", "a"], .001)
        np.testing.assert_allclose(result.score, result.raw - .001 * result.lengths)
        self.assertTrue(np.all(result.max_raw >= result.raw))
        self.assertEqual(result.index, 0)
        self.assertFalse(self.lib.columns.flags.writeable)

    def test_schema_order_and_discarded_columns(self):
        cfg = spec("affine")
        predict = m.build(cfg["params"], cfg["seed"], {})
        a, b = self.sample, fixture(self.lib, 37)
        self.assertTrue(all(not x.flags.writeable for x in a.values()))
        pa, pb = predict(a), predict(b)
        self.assertEqual((pb, pa), (predict(b), predict(a)))
        self.assertEqual(set(pa), set(m.FIELDS))
        self.assertTrue(all(type(x) is float and np.isfinite(x) for x in pa.values()))
        y = a["didv"].copy()
        y[:, abs(a["gate"]) > 30] = 1e20
        changed = dict(a, didv=m.readonly(y), current=m.readonly(-a["current"]))
        self.assertEqual(pa, predict(changed))
        np.testing.assert_array_equal(m.Match(self.lib, a, False).x,
                                      m.Match(self.lib, changed, False).x)


if __name__ == "__main__":
    unittest.main()
