"""Offline tests of the Challenge-1 extension (no network):

    py -3.14 -m unittest discover -s tests
"""
import inspect
import re
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afmac import challenges, engine  # noqa: E402
from afmac.c1x import algo_b, algo_c, drive, features, gp, quality, runner, safety, surrogate  # noqa: E402

NM = NN = 1e-9
QUIET = (lambda *a, **k: None)


def simulate(mod, cap, sample, cfg=None):
    ledger = safety.ForceLedger(cap)
    ctx = engine.Ctx(surrogate.AC240, dict(scan_rate=1.0, gain=30.0, points=128), log=QUIET)
    res = drive.simulate(mod.procedure(cfg or mod.Config(), ledger, log=QUIET), ctx, ledger, sample)
    return res, ledger, ctx


class Ledger(unittest.TestCase):
    def test_violation_bans_setting_and_more_aggressive_ones(self):
        L = safety.ForceLedger(3 * NN)
        L.record("tuning", 10 * NM, 0.5, 20.0, 1.0, 4 * NN)
        self.assertTrue(L.is_banned(10 * NM, 0.5, 20.0, 1.0))
        self.assertTrue(L.is_banned(12 * NM, 0.4, 25.0, 1.0))      # more aggressive
        self.assertFalse(L.is_banned(10 * NM, 0.55, 20.0, 1.0))    # gentler r
        self.assertFalse(L.is_banned(8 * NM, 0.5, 20.0, 1.0))      # smaller A0
        self.assertFalse(L.is_banned(10 * NM, 0.5, 15.0, 1.0))     # lower gain

    def test_margin_tightens_after_violations(self):
        L = safety.ForceLedger(10 * NN)
        m0 = L.margin()
        L.record("tuning", 10 * NM, 0.5, 20.0, 1.0, 11 * NN)
        self.assertLess(L.margin(), m0)

    def test_tuning_and_final_reported_apart(self):
        L = safety.ForceLedger(1 * NN)
        L.record("tuning", 3 * NM, 0.9, 12.0, 1.0, 1.2 * NN)
        L.record("final", 3 * NM, 0.9, 12.0, 1.0, 0.5 * NN)
        self.assertFalse(L.summary("tuning")["compliant"])
        self.assertTrue(L.summary("final")["compliant"])
        self.assertAlmostEqual(L.summary("tuning")["max_excess_nN"], 0.2, places=6)


class Physics(unittest.TestCase):
    def test_features(self):
        f = features.features(surrogate.AC240, 20 * NM, 0.6, 20.0, 1.0, 128, relief=10 * NM, f_cap=3 * NN)
        self.assertAlmostEqual(f["A_setpoint_nm"], 12.0)
        self.assertAlmostEqual(f["tracking_reserve_nm"], 8.0)
        self.assertAlmostEqual(f["response_time_ms"], 120 / (np.pi * 60.5e3) * 1e3)
        self.assertAlmostEqual(f["reserve_over_relief"], 0.8)

    def test_gain_ceiling_below_every_measured_onset(self):
        onsets = [(3.0, 33.0), (6.3, 59.6), (9.1, 47.7), (15.0, 45.0), (19.2, 42.8), (27.9, 38.1), (40.0, 30.0)]
        for A0, g in onsets:
            self.assertLess(safety.gain_ceiling(surrogate.AC240, A0 * NM), 0.75 * g)


class ForceModel(unittest.TestCase):
    def test_zero_and_negative_forces_are_kept(self):
        box = gp.Box(3 * NM, 60 * NM)
        A0 = np.array([3, 3, 4.3, 6.3, 9.1, 13.3]) * NM
        r = np.array([0.9, 0.95, 0.8, 0.7, 0.6, 0.5])
        f = np.array([0.0, -0.2, 0.3, 0.6, 1.1, 2.4]) * NN
        m = gp.ForceGP(surrogate.AC240, box).fit(A0, r, f)
        mu, sd = m.predict(A0, r)
        self.assertTrue(np.all(np.isfinite(mu)) and np.all(sd > 0))
        self.assertTrue(np.all(m.upper(A0, r) >= -gp.F_FLOOR))

    def test_upper_bound_grows_away_from_data(self):
        box = gp.Box(3 * NM, 60 * NM)
        A0 = np.array([3, 3, 3, 4.3]) * NM
        r = np.array([0.9, 0.8, 0.7, 0.9])
        m = gp.ForceGP(surrogate.AC240, box).fit(A0, r, np.array([0.2, 0.3, 0.45, 0.3]) * NN)
        _, sd_near = m.predict([3 * NM], [0.8])
        _, sd_far = m.predict([50 * NM], [0.4])
        self.assertGreater(sd_far[0], sd_near[0])


class Procedures(unittest.TestCase):
    def _never_repeats_offence(self, ledger):
        banned_so_far = []
        for rec in ledger.records:
            if rec["phase"] != "tuning":
                continue
            for a, rr, g, ra in banned_so_far:
                self.assertFalse(rec["A0"] >= 0.97 * a and rec["r"] <= rr + 1e-6 and rec["gain"] >= 0.97 * g
                                 and rec["rate"] >= 0.97 * ra, f"re-measured a banned setting: {rec}")
            if rec["over"]:
                banned_so_far.append((rec["A0"], rec["r"], rec["gain"], rec["rate"]))

    def test_budget_and_no_repeat_on_hostile_samples(self):
        # strong contact and a low gain cliff: violations are likely; none may be repeated
        for mod in (algo_b, algo_c):
            for seed in range(3):
                sample = surrogate.ToySample(depth=20 * NM, contact=4.0, cliff_scale=0.4, seed=seed)
                res, ledger, ctx = simulate(mod, 1 * NN, sample)
                self.assertLessEqual(len(ctx.lines), mod.Config().budget + 2)
                self._never_repeats_offence(ledger)
                self.assertIn("A0", res)

    def test_gain_never_above_ceiling(self):
        for mod in (algo_b, algo_c):
            res, ledger, ctx = simulate(mod, 10 * NN, surrogate.ToySample(depth=8 * NM, seed=4))
            for s in ctx.lines:
                self.assertLessEqual(s["gain"], max(mod.Config().g_tune, safety.gain_ceiling(surrogate.AC240, s["A0"])) + 1e-9)

    def test_c_falls_back_when_the_model_fails(self):
        orig = gp.ForceGP.fit

        def broken(self, *a, **k):
            raise RuntimeError("no model")
        gp.ForceGP.fit = broken
        try:
            res, ledger, ctx = simulate(algo_c, 3 * NN, surrogate.ToySample(depth=8 * NM, seed=5))
        finally:
            gp.ForceGP.fit = orig
        self.assertTrue(res["feasible"])
        self.assertTrue(any("failed" in f for f in res["fallbacks"]))

    def test_infeasible_reports_instead_of_pushing(self):
        sample = surrogate.ToySample(depth=8 * NM, contact=200.0, seed=6)
        res, ledger, ctx = simulate(algo_b, 1 * NN, sample)
        self.assertFalse(res["feasible"])
        self.assertLessEqual(len(ctx.lines), 6)

    def test_runner_takes_no_image_when_infeasible(self):
        """After an infeasible verdict the runner must not image (it would repeat an over-cap setting)."""
        calls = []
        stub = dict(feasible=False, A0=3 * NM, r=0.95, gain=7.5, rate=0.25, reason="test")
        saved = (runner.ch._present_scan, runner.core.prepare_ac, runner.drive.run_procedure,
                 runner.core.run_held)
        runner.ch._present_scan = lambda twin, scan: {"scan_rate": 1.0}
        runner.core.prepare_ac = lambda twin, log=print: surrogate.AC240
        runner.drive.run_procedure = lambda *a, **k: (dict(stub), [])
        runner.core.run_held = lambda *a, **k: calls.append(1) or dict(lines=[])
        try:
            res = runner.run(None, 1 * NN, algo="B", log=lambda *a: None)
            self.assertTrue(res["declined"])
            self.assertEqual(res["lines"], [])
            self.assertEqual(calls, [])
            runner.run(None, 1 * NN, algo="B", log=lambda *a: None, image_when_infeasible=True)
            self.assertEqual(calls, [1])
            stub.update(feasible=True, verified_final=False)
            self.assertTrue(runner.run(None, 1 * NN, algo="B", log=lambda *a: None)["declined"])
            self.assertEqual(calls, [1])
        finally:
            (runner.ch._present_scan, runner.core.prepare_ac, runner.drive.run_procedure,
             runner.core.run_held) = saved


class Isolation(unittest.TestCase):
    def test_package_never_reads_truth(self):
        for f in (ROOT / "afmac" / "c1x").glob("*.py"):
            if f.name == "surrogate.py":
                continue                      # the offline toy's own truth, evaluation only
            code = re.sub(r'""".*?"""', "", f.read_text(encoding="utf8"), flags=re.S)
            code = "\n".join(line.split("#")[0] for line in code.splitlines())
            self.assertNotIn("Truth", code.replace("SCORE_CHANNELS if score_channels", ""), f.name)
            self.assertNotIn("tip_radius", code, f.name)

    def test_version_a_is_the_original_function(self):
        src = inspect.getsource(runner.run)
        self.assertIn("ch.best_image_under_force(twin, f_max", src)
        self.assertIs(runner.ch, challenges)

    def test_observables_need_no_truth(self):
        d = surrogate.ToySample(seed=7)(10 * NM, 0.6, 20.0, 1.0)
        o = quality.line_observables(d, 10 * NM, 6 * NM)
        for k in ("amp_rms", "parachute", "tr_rt", "relief", "fmax"):
            self.assertTrue(np.isfinite(o[k]), k)


if __name__ == "__main__":
    unittest.main()
