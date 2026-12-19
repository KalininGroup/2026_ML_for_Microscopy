"""Benchmark and report helpers."""
import unittest

from sem_s1.bench import seeds_of, task_overrides
from sem_s1.report import wilson


class TestTools(unittest.TestCase):
    def test_seed_spec(self):
        self.assertEqual(seeds_of("0-3,7"), [0, 1, 2, 3, 7])
        with self.assertRaises(AssertionError):
            seeds_of("865")                                  # reserved seeds are refused

    def test_overrides(self):
        tasks = task_overrides(["pitch_factor=2.1", "guard.max_focus_jump_um=0"])
        self.assertTrue(all(t["pitch_factor"] == 2.1 for t in tasks.values()))
        self.assertTrue(all(t["guard"]["max_focus_jump_um"] == 0 for t in tasks.values()))
        with self.assertRaises(SystemExit):
            task_overrides(["no_such_key=1"])

    def test_wilson(self):
        lo, hi = wilson(390, 390)
        self.assertAlmostEqual(lo, 0.9902, places=3)
        self.assertAlmostEqual(hi, 1.0)


if __name__ == "__main__":
    unittest.main()
