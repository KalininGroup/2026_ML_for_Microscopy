import unittest

import numpy as np

from precision_stop import nested_new, average_repeats


class Precision(unittest.TestCase):
    def test_nested_grids_cover_without_duplicates(self):
        lat = (np.linspace(0, 19.9, 200), np.linspace(0, 19.9, 200))
        a = nested_new(0, 9, lat)
        b = nested_new(9, 17, lat)
        self.assertEqual(len(a), 81)
        self.assertEqual(len(b), 17 * 17 - 81)
        allp = np.round(np.vstack([a, b]), 9)
        self.assertEqual(len(np.unique(allp, axis=0)), 289)

    def test_average_repeats(self):
        rows = np.array([[1, 2, 3, 1.0, 5.0, 0.1], [1, 2, 3, 3.0, 7.0, 0.3], [0, 0, 1, 2.0, 2.0, 0.2]])
        out = average_repeats(rows)
        self.assertEqual(len(out), 2)
        r = out[(out[:, 0] == 1)][0]
        np.testing.assert_allclose(r[3:], [2.0, 6.0, 0.2])


if __name__ == "__main__":
    unittest.main()
