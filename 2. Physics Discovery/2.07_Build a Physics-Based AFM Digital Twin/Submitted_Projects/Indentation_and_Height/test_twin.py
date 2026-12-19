"""Checks derived from equilibrium, an undriven control and repeated scans."""

import unittest
from math import sqrt

from twin import PID, Probe, Scan, Site, interaction, scan_line, unloaded_height


class PhysicsTests(unittest.TestCase):
    def test_steady_contact_matches_independent_force_balance(self):
        probe = Probe(stiffness=1.4, radius_nm=24)
        for e, load, height, adhesion in [(0.4, 0.7, -0.1, 0.25), (1.2, 1.3, 0.45, 0)]:
            indentation = (3 * (load + adhesion) / (4 * e * sqrt(probe.radius_nm))) ** (
                2 / 3
            )
            (r,) = scan_line([Site(height, e, adhesion)], Scan(load_nn=load), probe)
            self.assertAlmostEqual(r.mean_force_nn, load, places=6)
            self.assertAlmostEqual(r.deflection_nm, load / probe.stiffness, places=6)
            self.assertAlmostEqual(
                r.z_nm + r.deflection_nm, height - indentation, places=6
            )

    def test_free_oscillator_at_resonance(self):
        off = PID(kp=0, ki=0, kd=0)
        (r,) = scan_line([Site(-50, 1)], Scan(mode="tapping", free_nm=5), pid=off)
        self.assertAlmostEqual(r.amplitude_nm, 5, places=4)
        self.assertAlmostEqual(r.phase_lag_deg, 90, places=3)
        self.assertEqual(r.peak_force_nn, 0)

    def test_tapping_controller_regulates_amplitude_while_phase_changes(self):
        scan = Scan(mode="tapping", cycles_per_pixel=80)
        firm, soft = scan_line([Site(0, 1), Site(0, 0.1)], scan)
        for r in (firm, soft):
            self.assertAlmostEqual(
                r.amplitude_nm, scan.free_nm * scan.amplitude_ratio, places=5
            )
            self.assertGreater(r.peak_force_nn, 0)
        self.assertGreater(firm.phase_lag_deg - soft.phase_lag_deg, 1.0)

    def test_two_loads_on_unrelated_profile(self):
        sites = [Site(-0.12, 0.16), Site(0.22, 0.3), Site(0.31, 0.89)]
        low, high = 0.24, 0.88
        lo, hi = [
            scan_line(sites, Scan(load_nn=f, cycles_per_pixel=72)) for f in (low, high)
        ]
        for a, b, site in zip(lo, hi, sites):
            self.assertAlmostEqual(
                unloaded_height(a.z_nm, b.z_nm, low, high), site.height_nm, places=5
            )

    def test_controller_does_not_read_the_height_as_output(self):
        sites = [Site(0, 1), Site(-0.7, 1)]
        r0, r1 = scan_line(sites, pid=PID(kp=0, ki=0, kd=0))
        self.assertEqual(r1.z_nm, r0.z_nm)
        self.assertGreater(r0.mean_force_nn, r1.mean_force_nn)
        a, b = scan_line(sites)
        self.assertAlmostEqual(b.z_nm - a.z_nm, -0.7, places=4)

    def test_contact_boundary_and_tail(self):
        s = Site(0.0, 0.9, 0.4)
        self.assertEqual(interaction(0, s, 24), -0.4)
        self.assertAlmostEqual(interaction(-1e-8, s, 24), -0.4)
        self.assertAlmostEqual(interaction(0.3, s, 24), -0.1)
        self.assertEqual(interaction(1, Site(0, 1), 24), 0)

    def test_ambiguous_load_pair(self):
        with self.assertRaises(ValueError):
            unloaded_height(0, 0, 0.5, 0.5)
