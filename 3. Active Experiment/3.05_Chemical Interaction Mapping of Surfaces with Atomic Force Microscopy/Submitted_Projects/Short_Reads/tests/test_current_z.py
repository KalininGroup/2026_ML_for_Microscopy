import unittest
from joint_scan import current_step


class TestCurrentStep(unittest.TestCase):
    def test_feedback(self):
        self.assertEqual(current_step([0], 5, 5), 2.2)
        self.assertLess(current_step([0,-.01],5,5),current_step([.001],5,5))

    def test_budget(self):
        for current in (0, .001, 100):
            z = 30
            for slots in range(15,0,-1):
                step = current_step([current],z,slots)
                self.assertTrue(.05-1e-9 <= step <= 2.2+1e-9)
                z -= step
            self.assertAlmostEqual(z,0)
        with self.assertRaises(ValueError):
            current_step([0],30,7)
