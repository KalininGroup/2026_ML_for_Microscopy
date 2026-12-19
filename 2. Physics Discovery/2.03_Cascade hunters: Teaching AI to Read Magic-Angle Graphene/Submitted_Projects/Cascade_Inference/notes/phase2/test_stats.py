"""Small arithmetic fixtures, no cases generated."""
from itertools import product
import unittest

import numpy as np

from .analyze import SPECS, exact_p, holm, paired, select


class Audit(unittest.TestCase):
    def test_weighted_signs(self):
        for counts in ((0, 0, 0), (2, 1, 2), (0, 0, 3)):
            weights = np.repeat((1, 2, 3), counts)
            signs = np.array(list(product((-1, 1), repeat=len(weights))))
            null = signs @ weights
            for k in null:
                self.assertAlmostEqual(exact_p(counts, k), (abs(null) >= abs(k)).mean())

    def test_adjustment(self):
        np.testing.assert_allclose(holm([.015, .04, .001, .01, 1]), [.045, .08, .005, .04, 1])

    def test_counts(self):
        hits = np.array([[1, 0], [1, 0], [1, 1], [0, 0], [0, 1]], bool)
        self.assertEqual(paired(slice(None), hits, 0, 1), dict(gained=2, lost=1, both=1, neither=1))

    def test_decision(self):
        # Boundary of the practical tie range is between nine and ten ticks.
        m = dict(ticks=[400, 460, 451, 450, 440], exact=np.array([[0, 0, 1, 1, 1]]),
                 ratio=np.ones((1, 5)), dt=np.zeros((1, 5)), de=np.zeros((1, 5)),
                 timing={s: dict(prediction_seconds=k) for k, s in enumerate(SPECS)})
        self.assertEqual(select([1, 2, 3], m, 480), [SPECS[2], SPECS[1]])
        self.assertEqual(select([], m, 480), [SPECS[0]])
