import unittest

import numpy as np

from afm.benchmark import paired_counts
from afm.compression import baselines, decode, encode, read
from afm.example import surface
from afm.metrics import errors, passed
from afm.sampling import reconstruct
from afm.sparse import reveal


class Reconstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = surface(34, n=50)[1]
        cls.pilots = np.arange(512)

    def test_only_second_half_is_used_for_dip(self):
        y = np.array([[-10, 2, -1, 0.0]])
        p = np.array([[-10, 2.25, -1.5, 0.0]])
        np.testing.assert_allclose(
            errors(y, p), [[np.sqrt(0.3125 / 4), 0.5, 0.25, 0.5]]
        )
        self.assertEqual(
            passed(
                np.array([[0.15, 0.50, 0.1, 0.1], [0.15, 0.50, 0.1, 0.101]])
            ).tolist(),
            [True, False],
        )

    def test_missing_points_cannot_change_prediction(self):
        y = self.x[:512]
        v = self.x[512:]
        for adaptive in [True, False]:
            a, p = reconstruct(y, v, 10, adaptive)
            np.testing.assert_equal(v[:, a], p[:, a])
            w = np.full_like(v, np.nan)
            w[:, a] = v[:, a]
            b, q = reconstruct(y, w, 10, adaptive)
            np.testing.assert_equal(a, b)
            np.testing.assert_equal(p, q)
            self.assertTrue(np.isfinite(q).all())

    def test_incomplete_training(self):
        v, _ = reveal(self.x, self.pilots, 114)
        chosen = np.isfinite(v)
        self.assertTrue((chosen.sum(0) == 256).all())
        self.assertTrue((chosen.sum(1) == 25).all())
        z = self.x.copy()
        z[:512][~chosen] = 9999
        np.testing.assert_equal(v, reveal(z, self.pilots, 114)[0])

    def test_protect_an_outlier(self):
        x = self.x.copy()
        x[-1, ::2] += 12
        x[-1, 1::2] -= 12
        packet = encode(x, self.pilots)
        self.assertIn(len(x) - 1, read(packet)["ix"])
        y = decode(packet, len(x))
        np.testing.assert_equal(y[-1], x[-1])
        self.assertTrue(passed(errors(x, y)).all())

    def test_compressors(self):
        raw = np.rint(self.x * 1000).astype("i2")
        a, b, e = baselines(self.x, raw)
        self.assertGreater(min(a, b), 0)
        self.assertLessEqual(e[:, 1].max(), 0.1)

    def test_pairs(self):
        rows = list(paired_counts(self.x[:512], 16, 10))
        self.assertTrue(all(sum(r[2:]) == 256 for r in rows))


if __name__ == "__main__":
    unittest.main()
