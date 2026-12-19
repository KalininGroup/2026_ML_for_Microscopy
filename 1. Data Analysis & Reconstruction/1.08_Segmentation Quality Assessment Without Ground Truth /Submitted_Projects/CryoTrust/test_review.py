import unittest

import numpy as np

from review import review


class TestReview(unittest.TestCase):
    def test_ranking(self):
        a = np.zeros((64, 64), dtype=np.uint8)
        a[15:45, 15:45] = 2
        b = np.roll(a, 10, axis=0)
        rows, heat = review(a * 100, [b, a, a, a])
        self.assertEqual(rows[-1]["candidate"], 1)
        self.assertEqual(heat.max(), 0.25)
        self.assertEqual(heat.min(), 0)

    def test_constant(self):
        a = np.zeros((8, 8), dtype=np.uint8)
        rows, _ = review(a, [a])
        self.assertTrue(rows[0]["constant"])
        self.assertIsNone(rows[0]["score"])
        self.assertEqual(rows[0]["edge_support"], 0)

    def test_bad_shape(self):
        a = np.ones((8, 8), dtype=np.uint8)
        with self.assertRaises(ValueError):
            review(a, [a[:-1]])
