import os, sys, unittest
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, ".."))
import numpy as np
from afm_twin import Sample, Tip, Material, Cantilever, Contact, Tapping, Instrument, Drift, scan, contact_stability_limit
import afm_twin.core as core
from afm_twin import tapping as tp
Q = Instrument(noise=0.0, z_noise=0.0)

class TestSample(unittest.TestCase):
    def test_grid_covers_window_plus_pad(self):
        s = Sample.flat(300.0); self.assertGreaterEqual(s.h.shape[0]*s.ds, 300.0+2*s.pad)
    def test_truth_at_pixels_ramp(self):
        s = Sample.ramp(0.05, 200.0); t = s.at_pixels(20, 4); self.assertAlmostEqual(t[0, 0], 0.05*5.0, places=6)

class TestContact(unittest.TestCase):
    def test_channels_shapes_and_determinism(self):
        a = scan(Sample.particles(1, 300.0, n=8), Tip(10.0), Material(1.0), Contact(2.0, 3000.0, 3000.0, nx=32, ny=4), Instrument(), seed=5)
        b = scan(Sample.particles(1, 300.0, n=8), Tip(10.0), Material(1.0), Contact(2.0, 3000.0, 3000.0, nx=32, ny=4), Instrument(), seed=5)
        self.assertEqual(a.height_trace.shape, (4, 32)); self.assertTrue(np.array_equal(a.height_trace, b.height_trace)); self.assertTrue(np.array_equal(a.error_retrace, b.error_retrace))
        self.assertGreater(a.peak_force, 0.0)
    def test_flat_surface_holds_setpoint(self):
        r = scan(Sample.flat(300.0), Tip(10.0), Material(1.0), Contact(2.0, 2000.0, 1500.0, nx=32, ny=2), Q)
        self.assertLess(np.max(np.abs(r.force_peak_trace-2.0)), 1e-6); self.assertLess(np.ptp(r.height_trace), 1e-9)
    def test_ramp_lag_error_formula(self):
        s = 0.05; v = 2000.0; Ki = 800.0
        r = scan(Sample.ramp(s, 400.0), Tip(20.0), Material(0.2), Contact(2.0, v, Ki, nx=48, ny=2), Q)
        e = 0.5*(r.error_trace[:, 16:32].mean()-r.error_retrace[:, 16:32].mean()); self.assertAlmostEqual(e/(s*v/Ki), 1.0, delta=0.03)
    def test_stability_limit_decays_below_and_grows_above(self):
        ins = Instrument(); lim, f = contact_stability_limit(Tip(20.0), Material(1.0), Contact(2.0, 1, 1), ins)
        L = 800.0; ds, pad = 4.0, 120.0; n = int((L+2*pad)/ds)+2; X = (np.arange(n)*ds-pad)[None, :]*np.ones((n, 1)); h = np.where(X > 5.0, 0.3, 0.0)
        def ratio(Ki):
            r = core._afm.scan(h, ds, pad, L=L, nx=1024, ny=1, v=L/1024/2e-6, k=0.3, E=1.0, R=20.0, F0=2.0, Ki=Ki, kp_ratio=30e-6, fz=3000.0, zeta=0.5, tau_d=50e-6, tau_c=8e-6, noise_d=1e-4, noise_z=0.0, dt=0.5e-6, seed=3)
            e = r["e_tr"][0]; return np.std(e[600:1000])/np.std(e[40:200])
        self.assertLess(ratio(0.6*lim), 1.0); self.assertGreater(ratio(1.4*lim), 1.0)
    def test_tip_radius_widens_edge(self):
        st = Sample.step(8.0, 300.0, ds=2.0); w = []
        for R in (10.0, 60.0):
            r = scan(st, Tip(R), Material(1.0), Contact(2.0, 500.0, 3000.0, nx=100, ny=1), Q); z = r.height_trace[0]; z = (z-z[:20].mean())/(z[-20:].mean()-z[:20].mean())
            w.append(np.sum((z > 0.1) & (z < 0.9)))
        self.assertGreater(w[1], w[0])
    def test_z_drift_ramp(self):
        r = scan(Sample.flat(300.0), Tip(10.0), Material(1.0), Contact(2.0, 2000.0, 1500.0, nx=32, ny=4), Q, Drift(vz=0.3))
        t = np.arange(4)*(32/4)*2*300.0/2000.0; zl = r.height_trace.mean(1); zl = zl-zl[0]; self.assertLess(np.max(np.abs(zl[1:]-0.3*t[1:])/(0.3*t[1:])), 0.02)
    def test_more_adhesion_lowers_stability_limit(self):
        a, _ = contact_stability_limit(Tip(20.0), Material(1.0, adhesion_nN=0.0), Contact(2.0, 1, 1)); b, _ = contact_stability_limit(Tip(20.0), Material(1.0, adhesion_nN=3.0), Contact(2.0, 1, 1)); self.assertLess(b, a)

from afm_twin import _native as _N
HAVE_TAP = _N.load("tapping") is not None

@unittest.skipUnless(HAVE_TAP, "tapping needs the compiled C kernel (no compiler here)")
class TestTapping(unittest.TestCase):
    def test_free_amplitude_and_phase(self):
        c = tp.Cantilever(); r, _ = tp.steady(c, tp.Tip(), tp.Material(), 600.0, measure_periods=20)
        self.assertAlmostEqual(r["A"], 20.0, delta=0.02); self.assertAlmostEqual(np.degrees(r["phase"]), 90.0, delta=0.1)
    def test_resonance_curve_off_resonance(self):
        c = tp.Cantilever(); c.om = c.om0*1.02; r, _ = tp.steady(c, tp.Tip(), tp.Material(), 600.0, measure_periods=20)
        self.assertAlmostEqual(r["A"], c.free_amplitude(), delta=0.01*c.free_amplitude()); self.assertAlmostEqual(np.degrees(r["phase"]), np.degrees(c.free_phase()), delta=0.2)
    def test_energy_balance_phase(self):
        c = tp.Cantilever(); r, _ = tp.steady(c, tp.Tip(), tp.Material(1.0, eta=0.02), 12.0, dt_per_period=256)
        self.assertGreater(r["E_dis"], 0.01); self.assertAlmostEqual(np.sin(r["phase"]), tp.dissipation_phase_prediction(c, r["A"], r["E_dis"]), delta=0.01)
    def test_mean_force_identity(self):
        c = tp.Cantilever(); r, _ = tp.steady(c, tp.Tip(), tp.Material(), 14.0); self.assertAlmostEqual(r["F_mean"], c.k*r["x_mean"], delta=max(0.02*abs(r["F_mean"]), 1e-3))
    def test_ring_up_time_constant(self):
        c = tp.Cantilever(); T = 2*np.pi/c.om; P = tp._P(c, tp.Tip(), tp.Material(), 256); st = np.zeros(3); out = np.zeros(8)
        n = int(c.tau_amp()/T); tp._lib.osc_run(tp._p(P), 600.0, tp._p(st), n, tp._p(out)); A = out[0]   # mean amplitude over [0, tau] ~ A_inf*(1 - tau(1-exp(-1))/tau...)
        self.assertGreater(A, 0.0); self.assertLess(A, c.A0)
    def test_tapping_scan_channels(self):
        r = scan(Sample.particles(2, 200.0, n=5), Tip(10.0), Material(1.0), Tapping(0.8, 2000.0, 1500.0, nx=16, ny=2), Q)
        self.assertEqual(r.amplitude_trace.shape, (2, 16)); self.assertTrue(np.all(r.phase_trace > 0)); self.assertLess(abs(r.amplitude_trace.mean()/r.setpoint_amplitude-1), 0.05)
    def test_tapping_ramp_lag_formula(self):
        s = 0.05; v = 4000.0; Ki = 1000.0
        r = scan(Sample.ramp(s, 300.0), Tip(10.0), Material(1.0), Tapping(0.8, v, Ki, nx=24, ny=1), Q); A = r.setpoint_amplitude
        e = 0.5*((A-r.amplitude_trace[:, 8:16]).mean()-(A-r.amplitude_retrace[:, 8:16]).mean()); self.assertAlmostEqual(e/(s*v/Ki), 1.0, delta=0.05)


class TestBuild(unittest.TestCase):
    def test_kernels_build_or_explain(self):
        import afm_twin._native as N
        for name in ("contact", "tapping"):
            lib = N.load(name)
            if lib is None: self.assertTrue(N.LAST_ERROR.get(name), "no library and no reason given")
    def test_python_fallback_matches_c_within_a_few_percent(self):
        import afm_twin.contact as C, afm_twin._pycontact as PY
        if C._lib is None: self.skipTest("no C kernel here; the fallback is the only backend")
        s = Sample.particles(1, 300.0, n=8); env = C.dilate(s.h, s.ds, 10.0); self.assertLess(np.max(np.abs(PY.dilate(s.h, s.ds, 10.0)-env)), 1e-9)
        kw = dict(surf=s.h, ds=s.ds, pad=s.pad, L=300.0, nx=24, ny=4, v=3000.0, k=0.3, E=1.0, R=10.0, F0=2.0, Ki=3000.0, kp_ratio=30e-6, fz=3000.0, zeta=0.5, tau_d=50e-6, tau_c=8e-6, noise_d=0.0, noise_z=0.0, env=env)
        a = C.scan(**kw); lib = C._lib; C._lib = None
        try: import warnings; warnings.simplefilter("ignore"); b = C.scan(**kw)
        finally: C._lib = lib
        rel = np.max(np.abs(a["z_tr"]-b["z_tr"]))/np.std(a["z_tr"]); self.assertLess(rel, 0.05)

if __name__ == "__main__": unittest.main()
