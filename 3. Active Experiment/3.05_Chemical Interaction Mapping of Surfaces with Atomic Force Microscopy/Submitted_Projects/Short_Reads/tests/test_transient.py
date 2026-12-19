import unittest
import numpy as np
from transient import estimate
from probe_dynamics import ProbeDynamics, ProbeSettings
from volume_gp import predict_layers


class Step:
    axes = dict.fromkeys("xyz",[0,1])

    def point(self,x,y,z):
        return dict(Current=0,FrequencyShift=-2-8*x)


class TransientTests(unittest.TestCase):
    def test_constant_height(self):
        s = ProbeSettings(28520,40)
        p = ProbeDynamics(Step(),s,0,0,0)
        from types import SimpleNamespace
        for x in (1,0,1):
            readings = [p.reading]+[p.advance(x,0,0,.001) for _ in range(3)]
            public = [SimpleNamespace(frequency_shift_hz=r.drive_shift_hz,
                      amplitude_pm=r.amplitude_pm,phase_error_rad=r.phase_error_rad)
                      for r in readings]
            self.assertAlmostEqual(estimate(public,s,.003),-2-8*x,places=4)

    def test_constant_planes(self):
        rows = np.array([[i,j,z,3*z] for z in reversed(range(16))
                         for i in range(8) for j in range(8)],float)
        np.testing.assert_allclose(predict_layers(rows,np.array([[1.,2.]]))[0],3*np.arange(16))
        with self.assertRaises(ValueError):
            predict_layers(rows[::-1],np.array([[1.,2.]]))
