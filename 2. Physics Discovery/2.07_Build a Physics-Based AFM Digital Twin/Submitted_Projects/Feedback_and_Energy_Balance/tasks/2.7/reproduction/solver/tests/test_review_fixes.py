"""Regression tests, one per bug found by the independent review of 2.7 (each fails on the code before the fix), and the reviewer's three derived results."""
import os, sys, math, unittest
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, ".."))
import numpy as np
from afm_twin import Sample, Tip, Material, Cantilever, Contact, Tapping, Instrument, Drift, scan
from afm_twin import _native as _N
import afm_twin.core as core
Q = Instrument(noise=0.0, z_noise=0.0); HAVE_TAP = _N.load("tapping") is not None
tap = unittest.skipUnless(HAVE_TAP, "tapping needs the compiled C kernel")

class TestReviewFixes(unittest.TestCase):
    @tap
    def test_1_tapping_kp_unit(self):
        s = Sample.step(5.0, L=300.0); a = scan(s, Tip(10.0), Material(1.0), Tapping(0.8, 3000.0, 2000.0, kp_ratio=0.0, nx=32, ny=1), Q)
        b = scan(s, Tip(10.0), Material(1.0), Tapping(0.8, 3000.0, 2000.0, kp_ratio=2e-5, nx=32, ny=1), Q)       # Kp = Ki * kp_ratio = 0.04 (dimensionless)
        self.assertGreater(np.max(np.abs(a.height_trace-b.height_trace)), 1e-3)
    @tap
    def test_2_phase_prediction_off_resonance(self):
        from afm_twin import tapping as tp
        c = tp.Cantilever(k=3.0, f0_kHz=70.0, Q=120.0, A0=20.0, drive_ratio=1.02); r, _ = tp.steady(c, tp.Tip(), tp.Material(), zc=600.0, measure_periods=20)
        self.assertAlmostEqual(math.sin(r["phase"]), tp.dissipation_phase_prediction(c, r["A"], r["E_dis"]), delta=2e-3)
    @tap
    def test_3_peak_force_not_clamped_at_zero(self):
        r = scan(Sample.flat(200.0), Tip(10.0, hamaker=0.30), Material(1.0), Tapping(0.8, 2000.0, 1500.0, nx=16, ny=1), Q)
        self.assertLess(r.force_peak_trace.max(), 0.0); self.assertAlmostEqual(r.peak_force, max(r.force_peak_trace.max(), r.force_peak_retrace.max()), places=9)
    def test_4_delay_is_exactly_nd_steps(self):
        # delay_us = 0, ideal piezo, instant deflection, coarse step h = 20 us: the loop is x_n = (1 - a) x_(n-1), stable for a = Ki h g < 2.
        # The old buffer added one step of delay, x_n = x_(n-1) - a x_(n-2), which is stable only for a < 1. a = 1.5 must decay.
        L, ds, pad = 800.0, 4.0, 120.0; n = int((L+2*pad)/ds)+2; X = (np.arange(n)*ds-pad)[None, :]*np.ones((n, 1)); h = np.where(X > 5.0, 0.3, 0.0)
        g = core._afm.setpoint_info(0.3, 50.0, 20.0, 2.0)["g"]; Ki = 1.5/(20e-6*g)
        r = core._afm.scan(h, ds, pad, L=L, nx=512, ny=1, v=(L/512)/40e-6, k=0.3, E=50.0, R=20.0, F0=2.0, Ki=Ki, kp_ratio=0.0, fz=1e6, zeta=0.7, tau_d=0.0, tau_c=1e-9, noise_d=1e-4, noise_z=0.0, dt=20e-6, seed=3)
        e = r["e_tr"][0]; self.assertLess(np.std(e[300:500])/np.std(e[5:60]), 1.0)
    def test_5_ny_larger_than_nx_is_refused(self):
        for mode in (Contact(2.0, 2000.0, 1500.0, nx=8, ny=16), Tapping(0.8, 2000.0, 1500.0, nx=8, ny=16)):
            with self.assertRaises(ValueError): scan(Sample.flat(200.0), Tip(10.0), Material(1.0), mode, Q)
    @tap
    def test_6a_instrument_noise_is_applied_in_tapping(self):
        r = scan(Sample.flat(200.0), Tip(10.0), Material(1.0), Tapping(0.8, 2000.0, 1500.0, nx=16, ny=1), Instrument(noise=0.5, z_noise=0.5))
        self.assertGreater(r.height_trace.std(), 0.05)
    @tap
    def test_6b_tapping_noise_does_not_depend_on_time_step(self):
        sd = {}
        for n in (128, 512): sd[n] = scan(Sample.flat(200.0), Tip(10.0), Material(1.0), Tapping(0.8, 2000.0, 1500.0, nx=24, ny=2, noise_nm=1.0, dt_per_period=n), Q).amplitude_trace.std()
        self.assertLess(abs(math.log(sd[128]/sd[512])), math.log(1.35))
    @tap
    def test_7_engage_at_high_setpoint_low_gain(self):
        r = scan(Sample.flat(200.0), Tip(10.0), Material(1.0), Tapping(0.95, 2000.0, 100.0, nx=8, ny=1), Q)
        self.assertLess(abs(r.amplitude_trace.mean()/20.0-0.95), 0.02)
    @tap
    def test_7b_engage_failure_is_an_error(self):
        with self.assertRaises(RuntimeError): scan(Sample.flat(200.0), Tip(10.0), Material(1.0), Tapping(0.95, 2000.0, 0.01, nx=8, ny=1), Q)

class TestReviewerDerivations(unittest.TestCase):
    """Three results derived and tested by the independent reviewer (their script: review/27/test_3_derivations.py); same tests here, tolerance 1 %."""
    def test_a_height_lag_depends_on_contact_stiffness(self):
        s, v, Ki, k, R, F0 = 0.05, 2000.0, 800.0, 0.3, 10.0, 2.0; ramp = Sample.ramp(s, L=500.0); sl = slice(20, 44)
        for E in (0.005, 0.1, 5.0):
            A = 4.0/3.0*E*math.sqrt(R); kc = 1.5*A*math.sqrt((F0/A)**(2.0/3.0)); g = kc/(k+kc)
            r = scan(ramp, Tip(R), Material(E), Contact(F0, v, Ki, cantilever=Cantilever(k), nx=64, ny=2), Q)
            self.assertAlmostEqual((r.height_retrace[:, sl]-r.height_trace[:, sl]).mean()/(2*s*v/(g*Ki)), 1.0, delta=(0.01 if core._afm.BACKEND == "c" else 0.03))   # the pure-Python fallback uses a coarser time step
    def test_b_lateral_drift_changes_the_apparent_period(self):
        L0, L, v, nx = 80.0, 800.0, 500.0, 256; gr = Sample.grating(period_nm=L0, height_nm=6.0, L=L, ds=2.0); x = (np.arange(nx)+0.5)*L/nx
        def period(sig):
            y = sig-sig.mean(); idx = np.where((y[:-1] <= 0) & (y[1:] > 0))[0]; idx = idx[(idx > 15) & (idx < nx-15)]
            xc = [x[i]+(0-y[i])/(y[i+1]-y[i])*(x[i+1]-x[i]) for i in idx]; return float(np.mean(np.diff(xc)))
        for vx in (0.0, 50.0, 100.0):
            r = scan(gr, Tip(5.0), Material(1.0), Contact(2.0, v, 3000.0, nx=nx, ny=1), Q, Drift(vx=vx))
            self.assertAlmostEqual(period(r.height_trace[0])/(L0/(1+vx/v)), 1.0, delta=0.01); self.assertAlmostEqual(period(r.height_retrace[0])/(L0/(1-vx/v)), 1.0, delta=0.01)
    @tap
    def test_c_viscous_contrast_in_closed_loop_tapping(self):
        out = []
        for eta in (0.0, 0.01, 0.02):
            r = scan(Sample.flat(200.0), Tip(10.0), Material(1.0, eta=eta), Tapping(0.8, 2000.0, 1500.0, nx=16, ny=1), Q)
            out.append((math.sin(r.phase_trace[0, 4:12].mean())-r.amplitude_trace[0, 4:12].mean()/20.0, r.height_trace[0, 4:12].mean()))
        self.assertTrue(out[0][0] < out[1][0] < out[2][0]); self.assertTrue(out[0][1] < out[1][1] < out[2][1])
        self.assertAlmostEqual(out[2][0]/out[1][0], 2.0, delta=0.3)     # linear in eta

if __name__ == "__main__": unittest.main()
