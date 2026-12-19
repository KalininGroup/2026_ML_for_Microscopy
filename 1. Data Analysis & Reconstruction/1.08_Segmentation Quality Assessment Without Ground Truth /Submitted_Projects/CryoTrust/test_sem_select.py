import unittest
import numpy as np
from sem_select import predict, ranked_rows


class SelectorTest(unittest.TestCase):
    def test_duplicate_winners(self):
        model = (np.ones(85), np.zeros((85, 4)), None)
        for values in ([2, 2, 0, 1], [0, 2, 1, 2]):
            score, ids = predict(model, np.repeat(np.array(values)[:, None], 85, axis=1))
            rows = list(ranked_rows("ABCD", score, ids))
            self.assertEqual([r["rank"] for r in rows], [1, 1, 3, 4])
            self.assertTrue(all(r["identity"] is None for r in rows))

    def test_secondary_assignment_tie(self):
        model = (np.ones(85), np.zeros((85, 4)), None)
        _, ids = predict(model, np.repeat(np.arange(4)[:, None], 85, axis=1))
        self.assertEqual(ids, [None, None, None, 0])

    def test_model_only(self):
        rows = list(ranked_rows("CAB", np.array([0.7, 0.8, 0.8]), None))
        self.assertEqual([(r["file"], r["rank"], r["tied"]) for r in rows],
                         [("A", 1, True), ("B", 1, True), ("C", 3, False)])
