"""One seed of S1-b on the official in-process harness (skipped when its dependencies are missing)."""
import unittest

try:
    from sem_s1.bench import run_one
    import cv2  # noqa: F401  (the twin needs OpenCV and numba)
    import numba  # noqa: F401
    HARNESS = True
except ImportError:
    HARNESS = False


@unittest.skipUnless(HARNESS, "simulator dependencies not installed (see README, Setup)")
class TestEndToEnd(unittest.TestCase):
    def test_s1b_seed0_passes(self):
        r = run_one("rose_adaptive", "S1-b", 0)
        self.assertIsNone(r["error"])
        self.assertTrue(r["passed"], r["checks"])
        self.assertLess(r["time_s"], 2.0)


if __name__ == "__main__":
    unittest.main()
