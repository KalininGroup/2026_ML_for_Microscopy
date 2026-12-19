"""Additional scans independent of saved results. All distances are in nm."""
import unittest
import numpy as np
from twin import Settings, scan
from verify import check


class Challenge(unittest.TestCase):
    def test_new_random_contact_conditions(self):
        rng = np.random.default_rng(27)
        for _ in range(12):
            modulus, radius, adhesion, load, k = rng.uniform(
                [.55, 8, .05, .8, 2], [3.2, 17, .55, 3.6, 4])
            height = rng.uniform(-.35, .35)
            cfg = Settings(radius_nm=radius, load_nN=load, k=k, settle=600)
            result = scan([height], modulus, adhesion, cfg)
            depth = ((load + adhesion) * .75 / (modulus * np.sqrt(radius)))**(2/3)
            expected = height - load/k - depth
            self.assertAlmostEqual(result['z_nm'][0], expected, delta=1e-5)
            self.assertAlmostEqual(result['mean_nN'][0], load, delta=1e-5)

    def test_translation_of_surface(self):
        for mode in ['contact', 'tapping']:
            h = np.linspace(0,.35,19)
            p = Settings(mode=mode, settle=600)
            a = scan(h, cfg=p)
            b = scan(h+.25, cfg=p)
            np.testing.assert_allclose(b['z_nm']-a['z_nm'], .25, atol=1e-5)

    def test_actuator_bandwidth(self):
        # First command follows a static cycle starting with z=q=0, Fa=0.
        for bw in [1000., 8000., 12000.]:
            p = Settings(settle=0, cycles=1, bandwidth_hz=bw)
            e = -p.load_nN / p.k
            u = e*(p.kp+p.ki_hz/p.f0_hz+p.kd_s*p.f0_hz)
            z = scan([0,0], adhesion_nN=0, cfg=p)['z_nm']
            self.assertAlmostEqual(z[1], u*(1-np.exp(-2*np.pi*bw/p.f0_hz)))

    def test_third_load_is_not_a_height_guarantee(self):
        slow, fast, patch = check(16), check(2), check(16,True)
        self.assertLess(slow[2], slow[1])
        self.assertLess(fast[0], .003)
        self.assertGreater(fast[2], 5*slow[2])
        self.assertGreater(patch[2], slow[2])
