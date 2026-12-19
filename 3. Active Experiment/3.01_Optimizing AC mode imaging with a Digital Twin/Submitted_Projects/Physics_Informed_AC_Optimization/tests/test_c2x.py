"""Offline tests of the Challenge-2 extension (no network):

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
from afmac.c2x import algo_b, algo_c, drive, features, gp, runner, surrogate  # noqa: E402
from afmac.c2x.guard import OperatorGuard  # noqa: E402

NM = NN = 1e-9
QUIET = (lambda *a, **k: None)


def line(phase_tr, phase_rt=None, force=20 * NN, A_sp=20 * NM, amp=None, n=128):
    pt = np.asarray(phase_tr, float)
    pr = np.asarray(phase_rt if phase_rt is not None else phase_tr, float)
    a = np.full(n, A_sp) if amp is None else np.asarray(amp, float)
    return dict(number=0, setpoint=A_sp, data=dict(
        Phase=dict(Trace=pt, Retrace=pr), MaxForce=dict(Trace=np.full(n, force), Retrace=np.full(n, force)),
        MinForce=dict(Trace=np.full(n, -5 * NN), Retrace=np.full(n, -5 * NN)),
        Height=dict(Trace=np.zeros(n), Retrace=np.zeros(n)), Amplitude=dict(Trace=a, Retrace=a)))


def simulate(mod, sample, cfg=None):
    ctx = engine.Ctx(surrogate.AC240, dict(scan_rate=1.0, gain=30.0, points=128), log=QUIET)
    res = drive.simulate(mod.procedure(cfg or mod.Config(), log=QUIET), ctx, sample)
    return res, ctx


class Features(unittest.TestCase):
    def test_exactly_90_is_not_repulsive_and_every_pixel_counts(self):
        p = np.full(128, 70.0)
        p[5] = 90.0
        f = features.line_features(line(p), A0=60 * NM, A_sp=20 * NM)
        self.assertEqual(f["nonrep"], 2)          # trace and retrace
        self.assertLess(f["rep_frac"], 1.0)
        self.assertAlmostEqual(f["margin"], 0.0)

    def test_coverage_thresholds(self):
        good = line(np.full(128, 70.0))
        p = np.full(128, 70.0)
        p[60] = 95.0
        cv = features.coverage([good] * 31 + [line(p)])
        self.assertEqual(cv["nonrep"], 2)
        self.assertFalse(cv["pass_100"])
        self.assertTrue(cv["pass_999"])           # 2 of 8192
        self.assertTrue(cv["pass_99"])

    def test_classes(self):
        p = np.full(128, 70.0)
        p[0] = 150.0
        d = line(p)
        f = features.line_features(d)
        self.assertEqual(features.classify_pixels(d, f, changed=False, run_start=True)["engagement"], 1)
        self.assertEqual(features.classify_pixels(d, f, changed=False, run_start=False)["turnaround"], 2)   # trace and retrace ends
        p = np.full(128, 70.0) + np.random.default_rng(0).normal(0, 0.5, 128)
        p[64] = 90.3
        d = line(p)
        self.assertEqual(features.classify_pixels(d, features.line_features(d), False, False)["boundary_noise"], 2)   # trace and retrace
        p = np.full(128, 89.5)
        p[40:44] = 90.5
        d = line(p)
        cl = features.classify_pixels(d, features.line_features(d), False, False)
        self.assertGreater(cl["marginal"], 0)
        self.assertEqual(cl["boundary_noise"], 0)
        p = np.full(128, 70.0)
        p[30:50] = 130.0
        d = line(p)
        self.assertGreater(features.classify_pixels(d, features.line_features(d), False, False)["switching"], 0)

    def test_saved_lists_work(self):
        d = line(np.full(128, 70.0))
        d["data"] = {c: {k: list(v) for k, v in dd.items()} for c, dd in d["data"].items()}
        self.assertEqual(features.line_features(d)["nonrep"], 0)


class Searches(unittest.TestCase):
    def test_b_finds_a_stable_point_within_budget(self):
        for kw in (dict(A_c=50 * NM), dict(A_c=40 * NM, mixed=0.1), dict(A_c=60 * NM, stiff_low_r=True)):
            res, ctx = simulate(algo_b, surrogate.RepToy(seed=2, **kw))
            self.assertTrue(res["feasible"], kw)
            self.assertGreaterEqual(res["margin_tuning"], algo_b.Config().m_req)
            self.assertLessEqual(len(ctx.lines), algo_b.Config().budget + 2)
            self.assertLessEqual(max(s["gain"] for s in ctx.lines), algo_b.Config().g_max + 1e-9)

    def test_b_reports_infeasible(self):
        res, ctx = simulate(algo_b, surrogate.RepToy(A_c=900 * NM, seed=3))
        self.assertFalse(res["feasible"])
        self.assertIn("reason", res)

    def test_candidates_are_judged_on_settled_lines(self):
        res, ctx = simulate(algo_b, surrogate.RepToy(A_c=50 * NM, seed=4))
        for c in res["candidates"]:
            self.assertFalse(ctx.lines[c["index"]]["changed"], c)

    def test_c_runs_and_falls_back_when_the_model_fails(self):
        res, ctx = simulate(algo_c, surrogate.RepToy(A_c=50 * NM, seed=5))
        self.assertTrue(res["feasible"])
        orig = gp.MarginGP.fit

        def broken(self, *a, **k):
            raise RuntimeError("no model")
        gp.MarginGP.fit = broken
        try:
            res, ctx = simulate(algo_c, surrogate.RepToy(A_c=50 * NM, seed=5))
        finally:
            gp.MarginGP.fit = orig
        self.assertTrue(res["feasible"])
        self.assertTrue(any("failed" in f for f in res["fallbacks"]))

    def test_c_selects_only_measured_points(self):
        res, ctx = simulate(algo_c, surrogate.RepToy(A_c=45 * NM, seed=6))
        measured = {(s["A0"], s["r"]) for s in ctx.lines}
        self.assertIn((res["A0"], res["r"]), measured)

    def test_gp_probability_tracks_the_margin(self):
        box = gp.Box(30 * NM, 100 * NM)
        A = np.array([40, 50, 60, 70, 80, 60, 60, 60]) * NM
        R = np.array([0.35] * 5 + [0.2, 0.5, 0.7])
        M = np.array([-40, -10, 5, 10, 14, 8, 1, -15])
        mg = gp.MarginGP(box).fit(A, R, M)
        p = mg.p_stable(np.array([75 * NM, 42 * NM]), np.array([0.35, 0.35]), 3.0)
        self.assertGreater(p[0], 0.7)
        self.assertLess(p[1], 0.1)


class Guard(unittest.TestCase):
    def setUp(self):
        self.g = OperatorGuard(surrogate.AC240, 60 * NM, 0.45, 10.0, 1.0, r_safe=0.3, m_req=3.0)

    def test_transient_does_not_raise_the_interaction(self):
        p = np.full(128, 75.0)
        p[0] = 150.0
        self.g.update(line(p, A_sp=0.45 * 60 * NM))
        self.assertAlmostEqual(self.g.r, 0.45)

    def test_persistent_marginal_moves_toward_r_safe(self):
        p = np.full(128, 85.0)
        p[30:34] = 90.6
        self.g.update(line(p, A_sp=0.45 * 60 * NM))
        self.assertLess(self.g.r, 0.45)

    def test_oscillation_cuts_gain(self):
        p = np.full(128, 75.0)
        amp = 27 * NM + 3 * NM * np.cos(np.arange(128) * np.pi)
        self.g.update(line(p, A_sp=27 * NM, amp=amp))
        self.assertLess(self.g.gain, 10.0)


class Isolation(unittest.TestCase):
    def test_package_never_reads_truth(self):
        for f in (ROOT / "afmac" / "c2x").glob("*.py"):
            if f.name == "surrogate.py":
                continue
            code = re.sub(r'""".*?"""', "", f.read_text(encoding="utf8"), flags=re.S)
            code = "\n".join(ln.split("#")[0] for ln in code.splitlines())
            self.assertNotIn("Truth", code.replace("SCORE_CHANNELS if score_channels", ""), f.name)
            self.assertNotIn("NormMean", code, f.name)
            self.assertNotIn("tip_radius", code, f.name)

    def test_version_a_is_the_original_function(self):
        src = inspect.getsource(runner.run)
        self.assertIn("ch.lowest_force_repulsive(twin, scan=scan", src)
        self.assertIs(runner.ch, challenges)


if __name__ == "__main__":
    unittest.main()


class SetpointCeiling(unittest.TestCase):
    def test_ctx_keeps_setpoint_inside_twin_range(self):
        from afmac.c2x import drive
        inst = surrogate.AC240
        ctx = drive.Ctx(inst, dict(scan_rate=1.0, gain=30.0, points=128), log=QUIET)
        s = ctx.set(A0=400e-9, r=0.95)
        self.assertLessEqual(s["setpoint_ac"], drive.SP_MAX + 1e-9)
        self.assertAlmostEqual(ctx.r * ctx.A0 / inst.amp_invols, drive.SP_MAX, places=6)   # recorded r is applied r
        s = ctx.set(A0=60e-9, r=0.5)                                                       # no effect when in range
        self.assertAlmostEqual(ctx.r, 0.5)

    def test_guard_respects_ceiling(self):
        from afmac.c2x import drive
        g = OperatorGuard(surrogate.AC240, A0=400e-9, r=0.95, gain=10.0, rate=1.0)
        self.assertLessEqual(g.settings()["setpoint_ac"], drive.SP_MAX + 1e-9)


class OscillationRule(unittest.TestCase):
    """Live numbers: lines past the gain cliff vs flat-sample noise at gain 10."""
    cliff = dict(lag1=-0.42, amp_err=0.0265, fmed=574e-9)
    flat = dict(lag1=-0.31, amp_err=0.003, fmed=20e-9)
    topo = dict(lag1=0.39, amp_err=0.010, fmed=25e-9)

    def test_lag1_rule_is_the_benchmarked_one(self):
        self.assertTrue(features.oscillating(self.cliff, "lag1"))
        self.assertTrue(features.oscillating(self.flat, "lag1"))       # the false positive found live
        self.assertFalse(features.oscillating(self.topo, "lag1"))

    def test_growth_rule_keeps_cliff_drops_flat_noise(self):
        self.assertTrue(features.oscillating(self.cliff, "growth"))
        self.assertFalse(features.oscillating(self.flat, "growth"))
        self.assertTrue(features.oscillating(dict(self.flat, fmed=90e-9), "growth", ref={"fmed": 20e-9}))

    def test_b_default_unchanged_and_b2_selectable(self):
        self.assertEqual(algo_b.Config().osc_rule, "lag1")
        self.assertIn('algo == "B2"', inspect.getsource(runner.run))

    def test_guard_growth_rule_does_not_cut_gain_on_flat_noise(self):
        d = surrogate.RepToy(A_c=40 * NM, seed=3)(60 * NM, 0.3, 10.0, 1.0)
        g = OperatorGuard(surrogate.AC240, 60 * NM, 0.3, 10.0, 1.0, osc_rule="growth")
        orig = features.line_features
        try:
            features.line_features = lambda *a, **k: dict(orig(*a, **k), lag1=-0.3, amp_err=0.003)
            for _ in range(5):
                g.update(d)
        finally:
            features.line_features = orig
        self.assertEqual(g.gain, 10.0)
