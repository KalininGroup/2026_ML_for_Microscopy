"""Offline tests for Challenge 5 (afmac/c5x): features, calibration, estimators, geometry,
and a leakage audit of the inference path.  py -3.14 -m unittest tests.test_c5x"""
import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afmac import tipest  # noqa: E402
from afmac.c5x import calib, data, features, geometry, models  # noqa: E402

C5 = ROOT / "afmac" / "c5x"


def rec(meds, R=10.0, probe="AC240", A0=4.0, r=0.5, sample="s", **agg):
    lines = [{"mf_med": m} for m in meds]
    a = features.aggregate(lines)
    a.update(agg)
    return dict(source="test", probe=probe, A0_nm=A0, r=r, sample=sample, family="flat", rough_set_nm=0.5,
                lines=lines, agg=a, raw_available=False, label=dict(R_nm=R, sample_params={}))


class Features(unittest.TestCase):
    def test_two_states_found_and_not_on_noise(self):
        self.assertIsNotNone(features.split_states([-6.8, -6.81, -6.82, -2.04]))
        self.assertIsNone(features.split_states([-1.50, -1.51, -1.49, -1.52, -1.50]))

    def test_envelope_matches_tipest(self):
        v = [-6.8, -6.81, -6.82, -2.04, -6.79]
        a = features.aggregate([{"mf_med": x} for x in v])
        self.assertAlmostEqual(a["envelope"], tipest.meniscus_value(np.array(v) * 1e-9) / 1e-9, 9)

    def test_line_features_raw(self):
        n = 64
        d = {"MinForce": {"Trace": np.full(n, -1.5), "Retrace": np.full(n, -1.5)},
             "Height": {"Trace": np.linspace(0, 1, n), "Retrace": np.linspace(0, 1, n)}}
        f = features.line_features(d)
        self.assertAlmostEqual(f["mf_med"], -1.5)
        self.assertLess(f["rough_d1"], 1e-6)
        self.assertLess(f["noise"], 1e-6)


class Calibration(unittest.TestCase):
    def test_A_rebuild_equals_deployed_table(self):
        leg = [r for r in data.legacy_tables() if r["probe"] == "AC240"]
        c = calib.build_A(leg)
        tab = json.loads((ROOT / "afmac" / "tip_tables" / "AC240.json").read_text())
        self.assertLess(np.max(np.abs(-c.y_raw - np.array(tab["minforce"]) / 1e-9)), 1e-9)
        for F in (-1.3, -1.6, -2.5, -6.0):
            self.assertAlmostEqual(calib.invert_A(c, F)[0], tipest.invert(tab, F * 1e-9)[0] * 1e9, 4)

    def test_pchip_curve_monotone_and_invertible(self):
        R = np.array([2, 5, 10, 20, 50, 100.0])
        F = -(1.2 + 0.05 * R)
        F[3] = F[2] + 0.01                                 # a small non-monotone wiggle
        c = calib.Curve(R, F, np.zeros_like(R))
        y = c.forward(np.exp(np.linspace(np.log(2), np.log(100), 200)))
        self.assertTrue(np.all(np.diff(y) >= -1e-12))
        for r in (3.0, 7.0, 30.0, 80.0):
            self.assertAlmostEqual(c.invert(-float(c.forward(r)))[0], r, 4)
        self.assertEqual(c.invert(-0.1)[1], "below")
        self.assertEqual(c.invert(-100)[1], "above")


class Estimators(unittest.TestCase):
    def setUp(self):
        self.train = []
        for s in ("a", "b", "c"):
            for R in (2, 5, 10, 20, 50, 100):
                self.train.append(rec([-(1.2 + 0.05 * R)] * 4, R=R, sample=s))

    def test_b_recovers_interpolated_radius(self):
        m = models.B().fit(self.train)
        p = m.predict(rec([-(1.2 + 0.05 * 30)] * 6, R=None))
        self.assertAlmostEqual(p["R"], 30, delta=1.5)
        self.assertLessEqual(p["lo"], p["R"])
        self.assertGreaterEqual(p["hi"], p["R"])

    def test_b_single_strong_line_not_trusted(self):
        m = models.B().fit(self.train)
        p = m.predict(rec([-2.2, -2.21, -2.19, -2.2, -6.2], R=None))
        self.assertTrue(any("possible larger tip" in f for f in p["flags"]))
        self.assertEqual(p["conf"], "low")
        p2 = m.predict(rec([-2.2, -2.21, -6.2, -6.21, -6.19], R=None))
        self.assertGreater(p2["R"], 80)

    def test_b_bimodal_pixels_use_lower_tail(self):
        """Intermittent meniscus inside lines: the line medians sit at the no-meniscus level (-2.2 nN), the 5 %
        pixel quantile at the meniscus level of a 100 nm tip (-6.2 nN): B must report a large tip."""
        m = models.B().fit(self.train)
        r = rec([-2.2] * 6, R=None, mf_p05=-6.2, mf_iqr=2.0)
        r["agg"]["line_p05"] = [-6.2] * 6
        p = m.predict(r)
        self.assertGreater(p["R"], 90)
        self.assertTrue(any("intermittent meniscus" in f for f in p["flags"]))
        r2 = rec([-2.2] * 6, R=None, mf_p05=-2.3, mf_iqr=0.02)          # unimodal: median used, ambiguity flagged
        self.assertLess(m.predict(r2)["R"], 30)

    def test_b_default_has_no_roughness_correction(self):
        self.assertFalse(models.B().rough)                              # rejected in grouped CV (docs/C5_report.md)

    def test_predict_never_reads_label(self):
        m = models.B().fit(self.train)
        r = rec([-1.7] * 5)
        r.pop("label")
        self.assertTrue(np.isfinite(m.predict(r)["R"]))
        a = models.A().fit(self.train)
        self.assertTrue(np.isfinite(a.predict(r)["R"]))

    def test_out_of_range_flagged(self):
        m = models.B().fit(self.train)
        p = m.predict(rec([-0.5] * 5))
        self.assertTrue(any("out of range" in f for f in p["flags"]))
        self.assertEqual(p["conf"], "low")


class Geometry(unittest.TestCase):
    def test_dilation_erosion(self):
        S = geometry.synthetic("rough", rng=np.random.default_rng(3))
        P = geometry.tip_profile(10, 20, 1.5625, 10)
        I = geometry.dilate1(S, P)
        self.assertTrue(np.all(I >= S - 1e-12))
        self.assertTrue(np.all(geometry.erode1(I, P) >= S - 1e-9))

    def test_blind_reconstruction_sharp_features_noise_free(self):
        pix, m = 1.5625, 12
        P = geometry.tip_profile(20, 20, pix, m)
        lines = [geometry.dilate1(np.roll(geometry.synthetic("particles"), 3 * i), P) for i in range(8)]
        g = geometry.bound_from_image(np.array(lines), pix, noise=0.0, m=m)
        self.assertAlmostEqual(g["R"], 20, delta=4)

    def test_flat_is_uninformative(self):
        g = geometry.bound_from_image(np.zeros((8, 64)), 1.5625, noise=0.05)
        self.assertFalse(g["informative"])


class FakeTwin:
    """Minimal stand-in for the twin API: a tip of radius R on a rough flat sample."""

    def __init__(self, F=-1.6, n_states=False):
        self.F, self.n_states, self.n, self.calls = F, n_states, 0, []

    def _call(self, method, path, body=None, **kw):
        self.calls.append(path)
        return {"settings": {"scan": {"mode": "AC Mode"}}, "summary": {}}

    def start_image(self, scan, hold=True):
        self.scan = scan
        return "fake"

    def lines(self, rid, channels=None):
        rng = np.random.default_rng(0)
        for i in range(self.scan["lines"]):
            F = self.F if not (self.n_states and i % 3 == 0) else -2.1
            mf = (F + rng.normal(0, 0.005, 64)) * 1e-9
            h = rng.normal(0, 0.3, 64) * 1e-9
            yield {"number": i, "data": {"MinForce": {"Trace": mf, "Retrace": mf}, "MaxForce": {"Trace": mf * 0, "Retrace": mf * 0},
                                         "Height": {"Trace": h, "Retrace": h + rng.normal(0, 0.05e-9, 64)},
                                         "Phase": {"Trace": np.full(64, 95.0), "Retrace": np.full(64, 95.0)},
                                         "Amplitude": {"Trace": np.full(64, 2e-9), "Retrace": np.full(64, 2e-9)}}}

    def next(self, rid, scan=None, params=None):
        assert params is None, "the estimator must not change parameters"
        self.n += 1

    def state(self, rid):
        return {"status": "done"}

    def stop(self, rid):
        pass


class Inference(unittest.TestCase):
    def test_measure_stops_early_when_stable_and_never_changes_params(self):
        from afmac import core
        from afmac.c5x import estimate
        inst = core.Instrument(k=3.43, f0=6e4, q=120, drive_freq=6e4, m_per_drive_volt=5e-7, amp_invols=5e-8,
                               free_phase=90, A0_tune=2e-8, probe="AC240")
        tw = FakeTwin()
        m = estimate.measure(tw, inst, {"A0": 4e-9, "r": 0.5, "gain": 10.0}, min_lines=9, max_lines=25)
        self.assertEqual(m["n_settled"], 9)
        self.assertIn("stable", m["stop"])
        self.assertFalse([c for c in tw.calls if "params" in c or "reset" in c])
        r = estimate.record_of(m, "AC240")
        train = [rec([-(1.2 + 0.05 * R)] * 4, R=R, sample=s) for s in "abc" for R in (2, 5, 10, 20, 50, 100)]
        p = models.B().fit(train).predict(r)
        self.assertAlmostEqual(p["R"], 8.0, delta=0.6)

    def test_measure_continues_on_two_states(self):
        from afmac import core
        from afmac.c5x import estimate
        inst = core.Instrument(k=3.43, f0=6e4, q=120, drive_freq=6e4, m_per_drive_volt=5e-7, amp_invols=5e-8,
                               free_phase=90, A0_tune=2e-8, probe="AC240")
        m = estimate.measure(FakeTwin(F=-6.8, n_states=True), inst, {"A0": 4e-9, "r": 0.5, "gain": 10.0},
                             min_lines=9, max_lines=25)
        self.assertEqual(m["n_settled"], 24)


class Leakage(unittest.TestCase):
    """The inference path (features, models' predict, geometry, estimate) must not touch
    hidden parameters or ground-truth channels."""

    def test_inference_sources_clean(self):
        bad = re.compile(r"tip_radius|[\"']half_angle[\"']|Truth|NormMean|put_settings|roughness_rms|E_sample|E_low|E_high|"
                         r"hamaker|\"depth\"|\[\"params\"\]|settings/reset")
        for f in ("features.py", "geometry.py", "estimate.py"):
            txt = (C5 / f).read_text(encoding="utf8")
            body = txt.split('"""', 2)[-1]                          # drop the module docstring
            code = "\n".join(line.split("#")[0] for line in body.splitlines())
            self.assertIsNone(bad.search(code), f)

    def test_models_predict_has_no_label_access(self):
        txt = (C5 / "models.py").read_text(encoding="utf8")
        for block in re.findall(r"    def (?:predict|value|correction|X)\(.*?(?=\n    def |\nclass |\Z)", txt, re.S):
            self.assertNotIn("label", block)

    def test_estimate_does_not_use_run_held(self):
        txt = (C5 / "estimate.py").read_text(encoding="utf8")
        self.assertNotIn("run_held(", txt)          # core.run_held returns the parameter block

    def test_original_tipest_untouched(self):
        self.assertTrue(hasattr(tipest, "estimate_tip") and hasattr(tipest, "invert"))
        tab = tipest.load_table("AC240")
        self.assertEqual(tab["method"].split(":")[0], "meniscus envelope")


if __name__ == "__main__":
    unittest.main()
