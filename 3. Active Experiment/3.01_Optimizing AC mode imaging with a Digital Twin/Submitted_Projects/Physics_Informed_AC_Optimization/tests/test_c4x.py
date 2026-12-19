"""Offline tests for Challenge 4 (afmac/c4x): features, states, RLS, initial tuning and the
final-frame controllers against the toy plant.  No twin access."""
import math
import re
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afmac import challenges as ch, core, engine  # noqa: E402
from afmac.c4x import control, drive, features, init, rls, runner, states, toy  # noqa: E402

NM, NN = 1e-9, 1e-9
QUIET = (lambda *a, **k: None)
INST = core.Instrument(k=3.43, f0=60.5e3, q=120, drive_freq=60.4e3, m_per_drive_volt=500e-9, amp_invols=54.5e-9,
                       free_phase=90, A0_tune=20e-9, probe="AC240")
SCAN = dict(scan_size=1e-6, points=128, lines=32, scan_rate=1.0, scan_angle=0)


def tune(**kw):
    m = toy.Toy(**kw)
    ctx = drive.Ctx(INST, SCAN, QUIET)
    ch_ = drive.simulate(init.procedure(log=QUIET), ctx, m)
    seed = [s for s in ctx.lines if abs(s["A0"] - ch_["A0"]) < 1e-15 and abs(s["r"] - ch_["r"]) < 1e-9]
    return ch_, ctx, seed, m


def frame(V, ch_, seed, gain=None, n=32, disturb=None, **kw):
    m = toy.Toy(seed=7, **kw)
    k2 = dict(ref=ch_["ref"], gain_ok=ch_["gain_ok"], cfg=states.StateConfig())
    if V in ("C", "D", "D2"):
        k2["seed_lines"] = seed
    c = control.CONTROLLERS[V](INST, ch_["A0"], ch_["r"], gain or ch_["gain"], 1.0, **k2)
    c.K0 = ch_["gain"]
    lines = drive.simulate_frame(c, m, n_lines=n, disturb=disturb)
    return c, lines


def ln(e, A_sp=6.6 * NM, n=128, fmax=0.5 * NN, h=None):
    e = np.asarray(e, float)
    h = np.zeros(n) if h is None else h
    return {"number": 0, "setpoint": A_sp, "data": {
        "Amplitude": {"Trace": A_sp + e, "Retrace": A_sp + e}, "Height": {"Trace": h, "Retrace": h},
        "MaxForce": {"Trace": np.full(n, fmax), "Retrace": np.full(n, fmax)},
        "MinForce": {"Trace": np.zeros(n), "Retrace": np.zeros(n)},
        "Phase": {"Trace": np.full(n, 100.0), "Retrace": np.full(n, 100.0)}}}


class Features(unittest.TestCase):
    def test_physics(self):
        p = features.physics(INST, 13.3 * NM, 0.5, 1.0)
        self.assertAlmostEqual(p["tau"], 120 / (math.pi * 60.5e3), places=9)
        self.assertAlmostEqual(p["dwell"], 1 / 256)
        self.assertAlmostEqual(p["reserve"], 6.65 * NM)

    def test_alternating_vs_white(self):
        alt = line_f = features.line_features(ln(1e-10 * (-1) ** np.arange(128)), 13.3 * NM, 6.6 * NM, 10)
        self.assertLess(alt["lag1"], -0.9)
        self.assertGreater(alt["hf_frac"], 0.9)
        smooth = features.line_features(ln(1e-10 * np.sin(np.linspace(0, 6, 128))), 13.3 * NM, 6.6 * NM, 10)
        self.assertGreater(smooth["lag1"], 0.9)
        self.assertLess(smooth["hf_frac"], 0.1)
        self.assertAlmostEqual(line_f["a_demand"], 1e-10 * 10, delta=1e-12)

    def test_nonfinite_and_missing(self):
        e = 1e-10 * np.random.default_rng(0).normal(size=128)
        e[5] = np.nan
        f = features.line_features(ln(e), 13.3 * NM, 6.6 * NM, 10)
        self.assertTrue(math.isfinite(f["amp_err"]))
        f2 = features.line_features({"number": 1, "data": {}}, 13.3 * NM, 6.6 * NM, 10)
        self.assertNotIn("amp_err", f2)

    def test_edge_shift(self):
        x = np.zeros(128)
        x[40:80] = 10 * NM
        d = ln(np.zeros(128), h=x)
        d["data"]["Height"]["Retrace"] = np.roll(x, 3)
        self.assertEqual(features.line_features(d, 13.3 * NM, 6.6 * NM, 10)["edge_shift_px"], -3)


class States(unittest.TestCase):
    def setUp(self):
        self.ref = dict(a_demand=1e-9, hf_frac=0.2, lag1=0.5, ring=1.5, fmax=1 * NN, f99=0.8 * NN)

    def test_severe(self):
        f = dict(a_demand=3.5e-9, hf_frac=0.8, lag1=-0.5, ring=3, fmax=40 * NN, f99=30 * NN)
        self.assertIn("OSC_SEVERE", states.diagnose(f, self.ref, states.StateConfig())["states"])

    def test_noise_flat_no_alarm(self):
        f = dict(a_demand=1.05e-9, hf_frac=0.6, lag1=-0.4, ring=2.8, fmax=0.6 * NN, f99=0.4 * NN)
        st = states.diagnose(f, dict(self.ref, hf_frac=0.6, lag1=-0.4, ring=2.8), states.StateConfig())["states"]
        self.assertIn("NOISE_HF", st)
        self.assertNotIn("OSC_WARN", st)
        self.assertNotIn("OSC_SEVERE", st)
        # the original rule (A) calls this line oscillating on lag1 alone
        self.assertTrue(engine.oscillating(None, {"lag1": -0.4}))

    def test_tracking_loss_and_force(self):
        f = dict(a_demand=1e-9, tracking_loss_frac=0.1, f99=6 * NN, fmax=7 * NN)
        st = states.diagnose(f, self.ref, states.StateConfig())["states"]
        self.assertIn("TRACK_LOSS", st)
        self.assertIn("FORCE", st)
        self.assertNotIn("STABLE", st)


class RLSTests(unittest.TestCase):
    def test_converges(self):
        rng = np.random.default_rng(1)
        m = rls.RLS(2, lam=1.0, p0=100)
        for _ in range(60):
            K = rng.uniform(5, 40)
            m.update([1, math.log(K)], 2.0 - math.log(K) + rng.normal(0, 0.03))
        self.assertAlmostEqual(m.theta[1], -1.0, delta=0.05)
        self.assertAlmostEqual(m.theta[0], 2.0, delta=0.15)

    def test_covariance_bounded_without_excitation(self):
        m = rls.RLS(3, lam=0.9, p0=10, p_max=1e3)
        for _ in range(500):
            m.update([1.0, math.log(20.0), 0.0], 1.0)
        self.assertTrue(np.all(np.isfinite(m.P)))
        self.assertLessEqual(np.trace(m.P), 1e3 + 1e-6)
        self.assertTrue(np.allclose(m.P, m.P.T))

    def test_nonfinite_skipped_and_outlier_robust(self):
        m = rls.RLS(2, lam=1.0)
        for K in (10, 12, 15, 19, 24):
            m.update([1, math.log(K)], 1 - math.log(K))
        th = m.theta.copy()
        self.assertIsNone(m.update([1, float("nan")], 1.0))
        np.testing.assert_allclose(m.theta, th)
        m.update([1, math.log(20)], 1 - math.log(20) + 3.0)          # one topographic outlier
        self.assertAlmostEqual(m.theta[1], th[1], delta=0.3)

    def test_cusum(self):
        c = rls.CUSUM(k=0.5, h=4)
        self.assertEqual(max(c.update(z) for z in [0.3, -0.2, 6.0, 0.1, -0.3, 0.2]), 1)   # one 6-sigma outlier trips h=4 ...
        c = rls.CUSUM(k=0.5, h=6)
        self.assertEqual(max(c.update(z) for z in [0.3, -0.2, 4.0, 0.1, -0.3, 0.2]), 0)   # ... a 4-sigma one does not at h=6
        c = rls.CUSUM(k=0.5, h=4)
        self.assertEqual(max(c.update(2.0) for _ in range(4)), 1)                       # persistent 2-sigma shift


class Init(unittest.TestCase):
    def test_never_crosses_estimated_ceiling(self):
        ch_, ctx, _, m = tune()
        self.assertEqual(ch_["stop"], "estimated ceiling")
        self.assertLessEqual(max(g for *_, g, _r in m.calls), ch_["ceiling_est"] + 1e-9)
        self.assertLess(max(g for *_, g, _r in m.calls), m.kc(ch_["A0"]))
        self.assertLessEqual(len(ctx.lines), 15)
        self.assertAlmostEqual(ch_["gain"], 0.85 * ch_["gain_ok"])

    def test_observed_instability_stops(self):
        ch_, ctx, _, m = tune(kc_coef=100)
        self.assertEqual(ch_["stop"], "instability observed")
        self.assertLess(ch_["gain"], m.kc(ch_["A0"]))

    def test_flat_negative_lag1_not_rejected(self):
        ch_, _, _, _ = tune(white=True, a=0.4e-9)
        self.assertIsNone(ch_["gain_first_bad"])
        self.assertGreater(ch_["gain"], 20)

    def test_force_reproducible_with_gain(self):
        ch_, _, _, _ = tune(force_gain=20)
        self.assertEqual(ch_["stop"], "force rises with gain")
        self.assertLess(ch_["gain_ok"], 20.001)

    def test_gain_clipping(self):
        ctx = drive.Ctx(INST, SCAN, QUIET)
        self.assertEqual(ctx.set(gain=500)["gain"], 100.0)
        self.assertEqual(ctx.set(gain=-3)["gain"], 0.5)


class Controllers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ch, _, cls.seed, _ = tune()

    def test_stable_no_changes(self):
        for V in ("fixed", "B"):
            c, _ = frame(V, self.ch, self.seed)
            self.assertEqual([e for e in c.log if e["decision"] != "hold"], [], V)
        for V in ("C", "D"):                  # model-guided moves only, after 3 lines, never above the verified gain
            c, _ = frame(V, self.ch, self.seed)
            moves = [e for e in c.log if e["decision"] != "hold"]
            self.assertTrue(all("model" in e["reason"] for e in moves), V)
            self.assertTrue(all(e["number"] >= 3 for e in moves), V)
            self.assertLessEqual(c.gain, self.ch["gain_ok"] + 1e-9, V)

    def test_flat_white_no_gain_hunting(self):
        ch_, _, seed, _ = tune(white=True, a=0.4e-9)
        for V in ("B", "D"):
            c, _ = frame(V, ch_, seed, white=True, a=0.4e-9)
            self.assertFalse([e for e in c.log if "cut" in e["decision"]], V)

    def test_oscillation_cut_once_then_settle(self):
        c, _ = frame("B", self.ch, self.seed, gain=1.15 * toy.Toy().kc(self.ch["A0"]))
        cuts = [e for e in c.log if e["decision"] == "gain cut"]
        self.assertGreaterEqual(len(cuts), 1)
        self.assertLess(c.gain, toy.Toy().kc(self.ch["A0"]))
        self.assertIn("severe", cuts[0]["reason"])

    def test_recovery_from_low_gain(self):
        c, _ = frame("B", self.ch, self.seed, gain=0.3 * self.ch["gain"])
        self.assertGreaterEqual(c.gain, 0.9 * self.ch["gain"] - 1e-9)
        n = next(i for i, e in enumerate(c.log) if e["gain_next"] >= 0.9 * self.ch["gain"])
        self.assertLessEqual(n, 14)

    def test_rate_limited_changes(self):
        c, _ = frame("B", self.ch, self.seed, gain=0.3 * self.ch["gain"])
        idx = [i for i, e in enumerate(c.log) if e["decision"] != "hold"]
        self.assertTrue(all(b - a >= 2 for a, b in zip(idx, idx[1:])))

    def test_topographic_spikes_no_gain_cut(self):
        c, _ = frame("B", self.ch, self.seed, spike_every=4, spike=30 * NN)
        self.assertFalse([e for e in c.log if "cut" in e["decision"]])

    def test_c_needs_data(self):
        c = control.C(INST, 13.3 * NM, 0.5, 20.0, 1.0, ref={}, gain_ok=25.0, seed_lines=())
        self.assertFalse(c.theta_ok())

    def test_d_detects_persistent_change_not_single(self):
        c, _ = frame("D", self.ch, self.seed, change_at=12, change_factor=1.6)
        self.assertTrue([e for e in c.log if "condition change" in e["reason"]])
        self.assertFalse([e for e in c.log if "cut" in e["decision"]])

    def test_d2_never_exceeds_tuned_gain_but_recovers(self):
        c, _ = frame("D2", self.ch, self.seed, gain=0.3 * self.ch["gain"])
        g = [e["gain_next"] for e in c.log]
        self.assertLessEqual(max(g), self.ch["gain"] + 1e-9)
        self.assertGreaterEqual(c.gain, 0.9 * self.ch["gain"] - 1e-9)
        d, _ = frame("D", self.ch, self.seed, gain=0.3 * self.ch["gain"])   # D itself is unchanged
        self.assertIsInstance(d, control.D)

    def test_d2_still_cuts_on_oscillation(self):
        c, _ = frame("D2", self.ch, self.seed, gain=1.6 * self.ch["gain_ok"])
        self.assertTrue([e for e in c.log if "cut" in e["decision"]])

    def test_d_reverts_bad_model_move(self):
        d = control.D(INST, 13.3 * NM, 0.5, 20.0, 1.0, ref=dict(a_demand=1e-9, hf_frac=0.2, lag1=0.5, ring=1.5,
                                                                    fmax=1 * NN, f99=0.8 * NN), gain_ok=25.0)
        d.last_model_K = 18.0
        out = d.decide({"a_demand": 1.4e-9, "gain_applied": 20.0, "amp_err": 7e-11, "slope_p95": 1e-10},
                       {"states": ["STABLE"], "evidence": {"growth": 1.4}})
        self.assertEqual(out[0], "gain revert")
        self.assertTrue(d.locked)
        self.assertEqual(d.gain, 18.0)


class Isolation(unittest.TestCase):
    def test_no_hidden_quantities_in_c4x(self):
        root = Path(__file__).resolve().parents[1] / "afmac" / "c4x"
        for p in root.glob("*.py"):
            src = p.read_text(encoding="utf8")
            code = re.sub(r'"""[\s\S]*?"""', "", src)
            code = "\n".join(l.split("#")[0] for l in code.splitlines())
            for bad in ("Truth", "NormMean", "tip_radius", "put_settings", "E_sample", "roughness", "depth"):
                if p.name == "runner.py" and bad in ("Truth", "NormMean"):
                    continue
                self.assertNotIn(bad, code, f"{p.name}: {bad}")

    def test_a_is_original(self):
        self.assertIs(runner.ch.self_tuning_feedback, ch.self_tuning_feedback)


if __name__ == "__main__":
    unittest.main()
