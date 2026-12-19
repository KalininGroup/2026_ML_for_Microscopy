"""Regression tests for tapping contact-event splitting and RK4-stage energy quadrature (Round 4)."""
import math, os, sys, unittest
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, ".."))
import numpy as np
from afm_twin import tapping as tp
from afm_twin import _native as _N

HAVE_TAP = _N.load("tapping") is not None
tap = unittest.skipUnless(HAVE_TAP, "tapping needs the compiled C kernel")


class TestTappingEnergyConservation(unittest.TestCase):
    @tap
    def test_conservative_t3_sweep_at_default_256(self):
        """Default 256 steps/period must satisfy |E_dis| <= 1e-3 nN nm on the conservative T3 sweep."""
        c = tp.Cantilever(); tip = tp.Tip(); mat = tp.Material(1.0, eta=0.0)
        sw = tp.sweep_zc(c, tip, mat, np.arange(18.0, 5.9, -2.0), dt_per_period=256)
        max_ed = max(abs(r["E_dis"]) for r in sw)
        max_sp = max(abs(math.sin(r["phase"]) - tp.dissipation_phase_prediction(c, r["A"], r["E_dis"])) for r in sw)
        self.assertLessEqual(max_ed, 1e-3)
        self.assertLessEqual(max_sp, 2e-3)

    @tap
    def test_conservative_stiff_sample_at_default_256(self):
        """Stiff SiO2-like sample (E* = 49 GPa, k = 40 N/m, Q = 400) must also conserve energy at 256 steps."""
        c = tp.Cantilever(k=40.0, f0_kHz=350.0, Q=400.0, A0=30.0)
        tip = tp.Tip(20.0, hamaker=0.064, a0=0.165)
        mat = tp.Material(49.0, eta=0.0)
        sw = tp.sweep_zc(c, tip, mat, np.arange(28.0, 9.9, -3.0), dt_per_period=256)
        max_ed = max(abs(r["E_dis"]) for r in sw)
        self.assertLessEqual(max_ed, 1e-3)

    @tap
    def test_viscous_dissipation_matches_fine_reference(self):
        """Viscous E_dis at 256 steps must agree with 2048 steps within 0.5% and satisfy phase balance."""
        c = tp.Cantilever(); tip = tp.Tip(); mat = tp.Material(1.0, eta=0.02)
        r256, _ = tp.steady(c, tip, mat, zc=12.0, dt_per_period=256)
        r2048, _ = tp.steady(c, tip, mat, zc=12.0, dt_per_period=2048)
        self.assertGreater(r256["E_dis"], 0.05)
        self.assertLess(abs(r256["E_dis"] - r2048["E_dis"]) / r2048["E_dis"], 0.005)
        self.assertLess(abs(math.sin(r256["phase"]) - tp.dissipation_phase_prediction(c, r256["A"], r256["E_dis"])), 2e-3)

    @tap
    def test_grazing_contact_conservative(self):
        """Grazing contact (gap_min barely below a0) must stay finite and conserve energy."""
        c = tp.Cantilever(k=40.0, f0_kHz=350.0, Q=400.0, A0=30.0)
        tip = tp.Tip(20.0, hamaker=0.064, a0=0.165)
        mat = tp.Material(49.0, eta=0.0)
        r, _ = tp.steady(c, tip, mat, zc=29.85, dt_per_period=256)
        self.assertTrue(math.isfinite(r["E_dis"]) and math.isfinite(r["A"]))
        self.assertLessEqual(abs(r["E_dis"]), 1e-3)


if __name__ == "__main__":
    unittest.main()
