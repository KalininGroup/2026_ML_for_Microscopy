"""Offline tests of the Challenge-3 extension (no network):

    py -3.14 -m unittest tests.test_c3x
"""
import inspect
import math
import re
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afmac import challenges, core  # noqa: E402
from afmac.c3x import algo_b, algo_b3, algo_c, drive, features, runner, toy  # noqa: E402
from afmac.c3x.guard import Supervisor  # noqa: E402

NM = NN = 1e-9
QUIET = (lambda *a, **k: None)
INST = core.Instrument(k=3.43, f0=60.5e3, q=120, drive_freq=60.4e3, m_per_drive_volt=500e-9, amp_invols=54.5e-9,
                       free_phase=90, A0_tune=20e-9, probe="AC240")
SCAN = dict(scan_size=1e-6, points=128, lines=32, scan_rate=1.0, scan_angle=0)


def line(phase, force=0.3 * NN, A_sp=14 * NM, amp=None, height=None, n=128, number=0):
    ph = np.asarray(phase, float)
    a = np.full(n, A_sp) if amp is None else np.asarray(amp, float)
    h = np.zeros(n) if height is None else np.asarray(height, float)
    F = np.full(n, force) if np.isscalar(force) else np.asarray(force, float)
    return dict(number=number, data=dict(Phase=dict(Trace=ph, Retrace=ph), MaxForce=dict(Trace=F, Retrace=F),
                                         MinForce=dict(Trace=np.full(n, -1 * NN), Retrace=np.full(n, -1 * NN)),
                                         Height=dict(Trace=h, Retrace=h), Amplitude=dict(Trace=a, Retrace=a)))


class Physics(unittest.TestCase):
    def test_response_time_and_dwell(self):
        p = features.physics(INST, 20 * NM, 0.7, 1.0, 1e-6, 128)
        self.assertAlmostEqual(p["tau"], 120 / (math.pi * 60.5e3))
        self.assertAlmostEqual(p["dwell"], 1 / 256)
        self.assertAlmostEqual(p["reserve"], 6 * NM)
        self.assertAlmostEqual(p["frame_seconds"], 32.0)
        self.assertAlmostEqual(p["velocity"], 2e-6)


class Features(unittest.TestCase):
    def test_exactly_90_is_not_attractive_and_every_reading_counts(self):
        ph = np.full(128, 120.0)
        ph[50] = 90.0
        f = features.line_features(line(ph), 20 * NM, 14 * NM)
        self.assertEqual(f["n"], 256)
        self.assertEqual(f["nonatt"], 2)
        im = features.image_features([line(ph)] * 4, 20 * NM, 14 * NM)
        self.assertEqual(im["readings"], 1024)
        self.assertEqual(im["nonatt"], 8)
        self.assertFalse(im["pass_100"])

    def test_classes(self):
        ph = np.full(128, 120.0)
        amp = np.full(128, 14 * NM)
        F = np.full(128, 0.2 * NN)
        ph[0] = 80                                 # first pixel after a run start
        ph[127] = 85                               # turnaround
        ph[40], amp[40] = 89, 19 * NM              # amplitude back toward free: tracking loss
        ph[60], F[60] = 70, 5 * NN                 # repulsive touch
        ph[80] = 88.5                              # near the reference, no touch
        ph[100] = 75                               # switching
        c, _ = features.classify_nonattractive(line(ph, force=F, amp=amp), 20 * NM, 14 * NM, run_start=True)
        self.assertEqual(c["first_pixel"], 1)
        self.assertEqual(c["turnaround"], 3)       # trace end + both retrace ends
        self.assertEqual(c["tracking_loss"], 2)
        self.assertEqual(c["repulsive_touch"], 2)
        self.assertEqual(c["near_reference"], 2)
        self.assertEqual(c["switching"], 2)

    def test_growth_oscillation_rule(self):
        self.assertFalse(features.oscillating(dict(lag1=-0.4, amp_err=0.005, fmed=0.3 * NN), dict(fmed=0.3 * NN)))
        self.assertTrue(features.oscillating(dict(lag1=-0.4, amp_err=0.03, fmed=0.3 * NN), dict(fmed=0.3 * NN)))
        self.assertTrue(features.oscillating(dict(lag1=-0.4, amp_err=0.005, fmed=5 * NN), dict(fmed=0.3 * NN)))


class Limits(unittest.TestCase):
    def test_rate_and_setpoint_inside_twin_range(self):
        ctx = drive.Ctx(INST, SCAN, QUIET)
        s = ctx.set(A0=80 * NM, r=0.95, gain=15, rate=25.0)
        self.assertLessEqual(s["scan_rate"], 10.0)
        self.assertLessEqual(s["setpoint_ac"], 4.9 + 1e-9)
        s = ctx.set(rate=0.01)
        self.assertGreaterEqual(s["scan_rate"], 0.1)


def _sim(mod, **kw):
    m = toy.Toy(**kw)
    ctx = drive.Ctx(INST, SCAN, QUIET)
    out = drive.simulate(mod.procedure(log=QUIET), ctx, m)
    return out, m, ctx


class Searches(unittest.TestCase):
    def test_b_stays_inside_its_bounds(self):
        for relief in (2 * NM, 20 * NM, 80 * NM):
            out, m, ctx = _sim(algo_b, relief=relief)
            self.assertTrue(out["feasible"])
            self.assertLessEqual(max(a for a, *_ in m.calls), 27.9 * NM * 1.001)
            self.assertLessEqual(max(g for _, _, g, _ in m.calls), 24.0)
            self.assertLessEqual(out["rate"], out["fastest_ok"] + 1e-9)
            self.assertLessEqual(out["tuning_lines"], algo_b.Config().budget + 3)
            if out["first_bad"]:
                self.assertLess(out["fastest_ok"], out["first_bad"])

    def test_b_final_rate_was_measured_good(self):
        out, *_ = _sim(algo_b, relief=20 * NM)
        good = [s["rate"] for s in out["speed_steps"] if s["ok"]]
        self.assertIn(out["fastest_ok"], good)
        self.assertAlmostEqual(out["rate"], 0.9 * out["fastest_ok"])

    def test_b_reports_infeasible(self):
        out, *_ = _sim(algo_b, a_c=1 * NM)            # everything repulsive
        self.assertFalse(out["feasible"])
        self.assertEqual(out["rate"], 1.0)

    def test_tall_relief_is_slower(self):
        lo, *_ = _sim(algo_b, relief=2 * NM)
        hi, *_ = _sim(algo_b, relief=80 * NM)
        self.assertGreater(lo["rate"], 3 * hi["rate"])

    def test_c_selects_measured_rates_and_closes_bracket(self):
        out, *_ = _sim(algo_c, relief=20 * NM)
        good = [s["rate"] for s in out["speed_steps"] if s["ok"]]
        self.assertIn(out["fastest_ok"], good)
        if out["first_bad"]:
            self.assertLessEqual(out["first_bad"] / out["fastest_ok"], 1.25 + 1e-9)

    def test_gp_tracks_a_trend(self):
        x = np.log([1, 2, 4, 8])
        y = 0.8 * x - 1.0
        m = algo_c.GP1(0.05).fit(x, y)
        mu, sd = m.predict(np.log([3.0]))
        self.assertAlmostEqual(mu[0], 0.8 * math.log(3) - 1.0, delta=0.1)
        self.assertGreater(sd[0], 0)


class DevFixes(unittest.TestCase):
    """v2 rules added after the dev set (headroom, oscillation retry, spike once)."""

    def test_final_rate_keeps_force_headroom(self):
        ctx = drive.Ctx(INST, SCAN, QUIET)
        ctx.lines = [dict(rate=1.0, sim_seconds=1.0)]
        st = lambda rate, ok, fmax: dict(rate=rate, r=0.5, gain=24.0, ok=ok, fmax=fmax * NN)  # noqa: E731
        steps = [st(2.0, True, 2.2), st(3.2, False, 6.6), st(2.53, True, 4.4), st(2.85, False, 6.3)]
        w = dict(feasible=True, A0=9 * NM, r=0.5, line=dict(p2p=14 * NM))
        out = algo_b.finish(ctx, algo_b.Config(), w, 24.0, 2.53, 2.85, steps, [], algo_b.Budget(24))
        self.assertAlmostEqual(out["rate"], 0.9 * 2.0)
        self.assertEqual(out["fastest_ok"], 2.53)

    def test_oscillation_gets_one_gain_cut(self):
        class Ringing(toy.Toy):
            def __call__(self, A0, r, gain, rate):          # ringing without force (as on dev c04)
                d = super().__call__(A0, r, gain, rate)
                if gain > 12 and rate > 3:
                    for k in ("Trace", "Retrace"):
                        d["data"]["Amplitude"][k] = A0 * r * (1 + 0.05 * (-1) ** np.arange(128))
                return d
        m = Ringing(relief=2 * NM)
        ctx = drive.Ctx(INST, SCAN, QUIET)
        out = drive.simulate(algo_b.procedure(log=QUIET), ctx, m)
        cuts = [s for s in out["speed_steps"] if s.get("gain_cut")]
        self.assertEqual(len(cuts), 1)
        self.assertTrue(cuts[0]["ok"])
        self.assertGreater(out["rate"], 3.0)
        self.assertLess(out["gain"], 12)

    def test_attractive_spike_slows_only_once(self):
        ref = dict(fmed=0.3 * NN, tr_rt=0.1 * NM, p2p=10 * NM)
        g = Supervisor(INST, 20 * NM, 0.7, 15.0, 4.0, ref, 0.6 * NM, rate_floor=1.0)
        g.start({})
        F = np.full(128, 0.3 * NN)
        F[60] = 40 * NN
        for i in range(5):
            g.update(line(np.full(128, 120.0), force=F, number=i))
        self.assertAlmostEqual(g.rate, 4.0 * 0.85)


AC160 = core.Instrument(k=26.0, f0=300e3, q=450, drive_freq=300e3, m_per_drive_volt=100e-9, amp_invols=39.24e-9,
                        free_phase=90, A0_tune=20e-9, probe="AC160")


def _sim3(inst=INST, **kw):
    m = toy.Toy(**kw)
    ctx = drive.Ctx(inst, SCAN, QUIET)
    out = drive.simulate(algo_b3.procedure(log=QUIET), ctx, m)
    return out, m


class B3Fixes(unittest.TestCase):
    def test_b_is_unchanged(self):
        self.assertEqual(algo_b.Config().budget, 24)
        self.assertAlmostEqual(algo_b._scale(AC160), math.sqrt(26 / 3.43))

    def test_energy_scaling_starts_small_on_ac160(self):
        out, m = _sim3(AC160, relief=2 * NM)
        self.assertAlmostEqual(m.calls[0][0], 9.15 * NM * math.sqrt(3.43 / 26), delta=0.01 * NM)
        self.assertLessEqual(max(a for a, *_ in m.calls), 27.9 * NM * math.sqrt(3.43 / 26) * 1.001)

    def test_relative_limits_when_2nN_is_infeasible(self):
        # AC160-like: contact force grows with A0 and is above 2 nN everywhere
        out, m = _sim3(AC160, relief=2 * NM, extra_force=lambda A0, r, g, rate: (2.0 + 0.3 * A0 / NM) * NN)
        self.assertFalse(out["feasible"])
        self.assertEqual(out["force_limits"], "relative")
        self.assertGreater(out["rate"], 1.5)
        self.assertGreaterEqual(min(a for a, *_ in m.calls), 2 * NM - 1e-12)       # amplitude floor

    def test_boundary_step_back(self):
        def f(A0, r, g, rate):    # repulsive impacts at 27.9 nm and at 19.2 nm with r 0.5
            return 30 * NN if (A0 > 25 * NM or (A0 > 18 * NM and r < 0.6)) else 0.0
        out, m = _sim3(relief=5 * NM, extra_force=f)
        self.assertTrue(out["feasible"])
        self.assertAlmostEqual(out["A0"] / NM, 13.26, delta=0.05)
        b, _, _ = _sim(algo_b, relief=5 * NM, extra_force=f)
        self.assertAlmostEqual(b["A0"] / NM, 19.2, delta=0.1)

    def test_gain_spike_is_a_failure(self):
        def f(A0, r, g, rate):    # spike on the first line at gain 24 only
            f.n = getattr(f, "n", 0) + (g > 20)
            return 20 * NN if (g > 20 and f.n == 1) else 0.0
        out, _ = _sim3(relief=5 * NM, extra_force=f)
        self.assertLess(out["gain"], 20)

    def test_supervisor_uses_relative_limits(self):
        ref = dict(fmed=0.3 * NN, tr_rt=0.1 * NM, p2p=10 * NM)
        g = Supervisor(AC160, 3 * NM, 0.7, 15.0, 3.0, ref, 0.6 * NM, rate_floor=1.0, f99_max=3 * NN, spike_max=6 * NN)
        g.start({})
        g.update(line(np.full(128, 120.0), force=2.5 * NN))
        self.assertEqual((g.r, g.rate), (0.7, 3.0))


class Supervision(unittest.TestCase):
    def _sup(self, adaptive=False):
        ref = dict(fmed=0.3 * NN, tr_rt=0.1 * NM, p2p=10 * NM)
        return Supervisor(INST, 20 * NM, 0.7, 15.0, 4.0, ref, 0.6 * NM, adaptive=adaptive, rate_floor=1.0, rate_cap=8.0)

    def test_tracking_loss_slows_down_not_gentler(self):
        g = self._sup()
        g.start({})
        ph, amp = np.full(128, 120.0), np.full(128, 14 * NM)
        ph[40], amp[40] = 89, 19 * NM
        g.update(line(ph, amp=amp))
        self.assertLess(g.rate, 4.0)
        self.assertEqual(g.r, 0.7)

    def test_touch_raises_r(self):
        g = self._sup()
        g.start({})
        ph, F = np.full(128, 120.0), np.full(128, 0.2 * NN)
        ph[60], F[60] = 70, 5 * NN
        g.update(line(ph, force=F))
        self.assertAlmostEqual(g.r, 0.75)

    def test_oscillation_cuts_gain(self):
        g = self._sup()
        g.start({})
        amp = 14 * NM * (1 + 0.05 * (-1) ** np.arange(128))
        g.update(line(np.full(128, 120.0), amp=amp))
        self.assertAlmostEqual(g.gain, 10.5)

    def test_adaptive_speeds_up_after_clean_lines_and_respects_cap(self):
        g = self._sup(adaptive=True)
        g.start({})
        for i in range(30):
            g.update(line(np.full(128, 120.0), number=i))
        self.assertGreater(g.rate, 4.0)
        self.assertLessEqual(g.rate, 8.0)
        self.assertEqual(self._sup().rate, 4.0)

    def test_never_below_floor(self):
        g = self._sup()
        g.start({})
        ph, amp = np.full(128, 120.0), np.full(128, 14 * NM)
        ph[40], amp[40] = 89, 19 * NM
        for i in range(30):
            g.update(line(ph, amp=amp, number=i))
        self.assertGreaterEqual(g.rate, 1.0)


class Isolation(unittest.TestCase):
    def test_package_never_reads_hidden_values(self):
        for f in (ROOT / "afmac" / "c3x").glob("*.py"):
            src = f.read_text(encoding="utf8")
            code = re.sub(r'"""[\s\S]*?"""', "", src)
            code = re.sub(r"#.*", "", code)
            code = code.replace("SCORE_CHANNELS if score_channels", "")
            for bad in ("Truth", "NormMean", "tip_radius", "put_settings", "E_sample", "roughness", "depth"):
                self.assertNotIn(bad, code, f"{f.name}: {bad}")

    def test_version_a_is_the_original_function(self):
        self.assertIn("challenges.fastest_attractive", inspect.getsource(runner._run_a).replace("ch.", "challenges."))
        self.assertTrue(callable(challenges.fastest_attractive))


if __name__ == "__main__":
    unittest.main()
