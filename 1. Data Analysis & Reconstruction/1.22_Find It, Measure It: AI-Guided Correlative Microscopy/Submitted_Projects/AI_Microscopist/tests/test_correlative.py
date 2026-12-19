"""Fast offline tests (no API key, no network).

Run:  .venv/bin/python -m unittest discover -s tests -v      (or: pytest tests)

Synthetic tests always run. Tests that need the hackathon data are skipped automatically when
"Hackathon 3 - Quantum Design Challenge/" is absent. No test calls the Claude API or runs a full field analysis.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import correlative_engine as ce  # noqa: E402
import agent_microscopist as am  # noqa: E402

HAVE_DATA = (ce.DATA_ROOT / "Wire_Dataset").exists() and any(ce.DATA_ROOT.glob("FusionScope_Hackathon_Brass*"))


def _texture(n, seed, smooth=2.0):
    rng = np.random.default_rng(seed)
    return ce.nan_gaussian(rng.normal(size=(n, n)).astype(np.float32), smooth)


# =============================================================================== frames
class TestFrame(unittest.TestCase):
    def setUp(self):
        self.f = ce.Frame(10.0, -5.0, 30.0, 15.0, 101, 201)  # px = 0.1, py = 0.2

    def test_pixel_pitch_and_bounds(self):
        self.assertAlmostEqual(self.f.px, 0.1)
        self.assertAlmostEqual(self.f.py, 0.2)
        # bounds are pixel edges: half a pixel beyond the first/last pixel centres
        np.testing.assert_allclose(self.f.bounds, (9.95, 30.05, -5.1, 15.1))
        self.assertAlmostEqual(self.f.width_um, 20.1)

    def test_world_pixel_roundtrip(self):
        rng = np.random.default_rng(0)
        r, c = rng.uniform(-3, 120, 50), rng.uniform(-3, 220, 50)
        x, y = self.f.pix_to_world(r, c)
        r2, c2 = self.f.world_to_pix(x, y)
        np.testing.assert_allclose(r2, r, atol=1e-9)
        np.testing.assert_allclose(c2, c, atol=1e-9)
        # pixel [0, 0] centre is (x0, y0); last pixel centre is (x1, y1)
        np.testing.assert_allclose(self.f.pix_to_world(0, 0), (10.0, -5.0))
        np.testing.assert_allclose(self.f.pix_to_world(100, 200), (30.0, 15.0))

    def test_transformed_shift_and_scale(self):
        g = self.f.transformed(dx=1.5, dy=-2.0)
        np.testing.assert_allclose(g.bounds, np.add(self.f.bounds, (1.5, 1.5, -2.0, -2.0)))
        h = self.f.transformed(scale=2.0)  # about the centre
        self.assertAlmostEqual(h.px, 0.2)
        self.assertAlmostEqual((h.x0 + h.x1) / 2, (self.f.x0 + self.f.x1) / 2)

    def test_from_bounds_covers_requested_window(self):
        g = ce.Frame.from_bounds(0.0, 10.0, -4.0, 6.0, 0.5)
        np.testing.assert_allclose(g.bounds, (0.0, 10.0, -4.0, 6.0))
        self.assertEqual(g.shape, (20, 20))

    def test_frame_from_sidecar_layouts(self):
        # instrument layout: xStart/xEnd map to the first/last pixel centres
        fr, how = ce.frame_from_sidecar({"frame": {"xStart": 100.0, "xEnd": 127.0, "yStart": -50.0, "yEnd": -23.0}},
                                        (28, 28))
        self.assertEqual(how, "frame xStart/xEnd")
        self.assertAlmostEqual(fr.px, 1.0)
        np.testing.assert_allclose(fr.bounds, (99.5, 127.5, -50.5, -22.5))
        # flat region_*_um layout (wire dataset)
        fr2, how2 = ce.frame_from_sidecar({"scan_width_um": 60.0, "scan_height_um": 60.0, "region_origin_x_um": -30.0,
                                           "region_origin_y_um": -60.0}, (500, 500))
        self.assertEqual(how2, "flat region_*_um")
        self.assertAlmostEqual(fr2.x0, -30.0)
        self.assertAlmostEqual(fr2.x1, 30.0)
        with self.assertRaises(ValueError):
            ce.frame_from_sidecar({"nothing": 1}, (10, 10))

    def test_resample_identity_and_nan_outside(self):
        a = _texture(64, 1)
        f = ce.Frame(0, 0, 6.3, 6.3, 64, 64)
        np.testing.assert_allclose(ce.resample(a, f, f), a, atol=1e-5)
        g = ce.Frame(-10, -10, -5, -5, 10, 10)  # disjoint window
        self.assertTrue(np.isnan(ce.resample(a, f, g)).all())


# =============================================================================== registration
class TestRegistration(unittest.TestCase):
    """A textured target and a crop of it placed at a deliberately wrong nominal position."""

    PX = 0.1

    @classmethod
    def setUpClass(cls):
        n = 240
        cls.big = _texture(n, 7)
        cls.ref = ce.Channel("ref", "se", cls.big, ce.Frame(0, 0, (n - 1) * cls.PX, (n - 1) * cls.PX, n, n), "ref")
        r0, c0, m = 60, 80, 110
        crop = cls.big[r0:r0 + m, c0:c0 + m].copy()
        true_x0, true_y0 = c0 * cls.PX, r0 * cls.PX
        cls.err = (1.3, -0.7)  # nominal = true - err  ->  registration must recover +err
        nom = ce.Frame(true_x0 - cls.err[0], true_y0 - cls.err[1],
                       true_x0 - cls.err[0] + (m - 1) * cls.PX, true_y0 - cls.err[1] + (m - 1) * cls.PX, m, m)
        cls.mov = ce.Channel("mov", "afm_height", crop, nom, "mov")
        cls.noise = ce.Channel("noise", "afm_height", _texture(m, 99), nom, "mov")
        cls.spec = ce.RegSpec("mov", "ref", "mov", "ref", ("highpass", "gradmag"), (1.0,))

    def test_recovers_known_shift(self):
        r = ce.register_pair(self.ref, self.mov, self.spec)
        self.assertTrue(r["accepted"], r.get("reason"))
        self.assertTrue(all(r["gates_passed"].values()))
        self.assertAlmostEqual(r["dx_um"], self.err[0], delta=self.PX)
        self.assertAlmostEqual(r["dy_um"], self.err[1], delta=self.PX)
        self.assertGreaterEqual(r["peak_z"], ce.REG_MIN_Z)
        self.assertLess(r["sigma_um"], 0.5)

    def test_unrelated_image_falls_back_to_nominal(self):
        r = ce.register_pair(self.ref, self.noise, self.spec)
        self.assertFalse(r["accepted"])
        self.assertEqual((r["dx_um"], r["dy_um"]), (0.0, 0.0))
        self.assertEqual(r["sigma_um"], ce.NOMINAL_SIGMA_UM)
        self.assertEqual(ce.NOMINAL_SIGMA_UM, 10.0)

    def _with_gate(self, name, value):
        old = getattr(ce, name)
        setattr(ce, name, value)
        try:
            return ce.register_pair(self.ref, self.mov, self.spec)
        finally:
            setattr(ce, name, old)

    def test_each_gate_is_enforced(self):
        for name, gate in (("REG_MIN_Z", "z"), ("REG_MIN_NCC", "ncc"), ("REG_MIN_RATIO", "ratio")):
            with self.subTest(gate=name):
                r = self._with_gate(name, 1e9)
                self.assertFalse(r["accepted"])
                self.assertFalse(r["gates_passed"][gate])
                self.assertEqual(r["sigma_um"], ce.NOMINAL_SIGMA_UM)
                self.assertEqual((r["dx_um"], r["dy_um"]), (0.0, 0.0))
                self.assertAlmostEqual(r["candidate_dx_um"], self.err[0], delta=self.PX)  # candidate still reported

    def test_method_agreement_gate(self):
        # a z-exemption above any real z forces the agreement gate to bite whenever methods disagree;
        # with agreeing methods the gate must still pass
        r = self._with_gate("REG_AGREE_Z_EXEMPT", 1e9)
        self.assertTrue(r["gates_passed"]["method_agreement"])
        self.assertTrue(r["accepted"])

    def test_default_thresholds(self):
        self.assertEqual((ce.REG_MIN_Z, ce.REG_MIN_NCC, ce.REG_MIN_RATIO, ce.REG_AGREE_Z_EXEMPT), (6.0, 0.12, 1.05, 10.0))

    def test_register_field_applies_and_falls_back(self):
        fld = ce.Field("synthetic", "f", "test", "ref")
        fld.channels = {"ref": self.ref, "mov": copy.copy(self.mov), "noise": copy.copy(self.noise)}
        fld.channels["noise"].group = "noisegrp"
        fld.reg_specs = [self.spec, ce.RegSpec("noisegrp", "ref", "noise", "ref", ("highpass", "gradmag"), (1.0,))]
        reg = ce.register_field(fld, verbose=False)
        self.assertTrue(reg["mov"]["accepted"])
        np.testing.assert_allclose(fld.channels["mov"].wframe.x0, self.mov.frame.x0 + self.err[0], atol=self.PX)
        self.assertFalse(reg["noisegrp"]["accepted"])
        self.assertEqual(ce.group_sigma(fld, "noisegrp"), math.hypot(ce.NOMINAL_SIGMA_UM, 0.0))
        self.assertEqual(fld.channels["noise"].wframe.bounds, fld.channels["noise"].frame.bounds)


# =============================================================================== agent: blind isolation + prompts
@unittest.skipUnless(HAVE_DATA, "hackathon data not present")
class TestBlindIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.blind = am.MicroscopistSession("nb3sn_wire", Path(cls.tmp.name) / "b", blind=True, verbose=False)
        cls.open = am.MicroscopistSession("nb3sn_wire", Path(cls.tmp.name) / "o", blind=False, verbose=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_non_blind_has_afm20_registered_to_se(self):
        f = self.open.fld()
        self.assertIn("afm20_topography", f.channels)
        spec = [r for r in f.reg_specs if r.moving_group == "afm20"]
        self.assertEqual(len(spec), 1)
        self.assertEqual((spec[0].target_group, spec[0].target_channel), ("sem", "se"))

    def test_blind_strips_channels_specs_and_notes(self):
        f = self.blind.fld()
        self.assertFalse(any("afm20" in c.lower() for c in f.channels))
        self.assertFalse(any("afm20" in (r.moving_group + r.target_group).lower() for r in f.reg_specs))
        self.assertFalse(any("afm20" in n.lower() for n in f.notes))
        self.assertFalse(any("afm20" in n.lower() for c in f.channels.values() for n in c.notes))
        self.assertNotIn("20 um AFM", f.description)

    def test_blind_tool_output_has_no_afm20(self):
        out = am._j(self.blind.list_available_channels("nb3sn_wire")["text"])
        self.assertNotIn("afm20", out.lower())

    def test_blind_does_not_touch_shared_toolbox(self):
        self.assertIsNot(self.blind.tb, self.open.tb)
        self.assertIn("engine", str(self.blind.tb.out_root))


class TestPrompts(unittest.TestCase):
    def test_query_is_embedded_and_bounded(self):
        p = am.task_prompt("brass", False, "Find Cu-rich regions   with relief")
        self.assertIn("<operator_request>Find Cu-rich regions with relief</operator_request>", p)
        long = am.task_prompt("brass", False, "x" * 5000)
        self.assertLess(long.count("x"), am.MAX_QUERY_CHARS + 50)
        self.assertNotIn("operator_request", am.task_prompt("brass", False))

    def test_blind_and_query_are_mutually_exclusive(self):
        with self.assertRaises(ValueError):
            am.task_prompt("nb3sn_wire", True, "anything")

    def test_tool_schemas_are_strict_compatible(self):
        def walk(s, path):
            if s.get("type") == "object":
                self.assertIs(s.get("additionalProperties"), False, path)
                for k in s.get("required", []):
                    self.assertIn(k, s["properties"], path)
                for k, v in s.get("properties", {}).items():
                    walk(v, f"{path}.{k}")
            if s.get("type") == "array":
                walk(s.get("items", {}), path + "[]")
        for t in am.TOOLS:
            walk(t["input_schema"], t["name"])
        names = [t["name"] for t in am.TOOLS]
        self.assertEqual(len(names), 5)
        plan_item = am.TOOLS[-1]["input_schema"]["properties"]["recommendations_json"]["items"]
        self.assertIn("field", plan_item["properties"])
        self.assertNotIn("field", plan_item["required"])

    def test_validate_input(self):
        self.assertIsNone(am.validate_input("list_available_channels", {"sample_name": "brass"}))
        self.assertIn("missing", am.validate_input("inspect_roi_crop", {"sample_name": "brass", "x_um": 1.0}))
        self.assertIn("unexpected", am.validate_input("list_available_channels", {"sample_name": "brass", "z": 1}))
        self.assertIn("not in", am.validate_input("list_available_channels", {"sample_name": "steel"}))
        self.assertIn("expected number", am.validate_input("inspect_roi_crop", {"sample_name": "brass", "x_um": "a",
                                                                                 "y_um": 1.0, "box_um": 2.0}))


# =============================================================================== agent: plan validator
@unittest.skipUnless(HAVE_DATA, "hackathon data not present")
class TestPlanValidator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.s = am.MicroscopistSession("brass", Path(cls.tmp.name), verbose=False)
        cls.main_b = cls.s.field_bounds("main")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.s.state.update({"compare": ["main"], "inspect": [{"field": "main"}, {"field": "main"}]})
        self.s.plan = None

    def rec(self, **kw):
        cx = (self.main_b[0] + self.main_b[1]) / 2
        cy = (self.main_b[2] + self.main_b[3]) / 2
        r = dict(rank=1, x_um=cx, y_um=cy, fov_um=5.0, modality="high_res_afm", pixel_size_nm=10.0,
                 contrast_hypothesis="mixed", justification="AFM trace shows +40 nm relief; BSD composition z -4 " * 2,
                 evidence_channels=["afm_trace"], uncertainty=0.4, expected_information_gain="test", roi_ids=[])
        r.update(kw)
        return r

    def log(self, recs):
        return self.s.log_next_measurement_plan("brass", recs, "summary")["text"]

    def test_accepts_valid_plan_and_saves(self):
        out = self.log([self.rec()])
        self.assertEqual(out["status"], "accepted", out)
        self.assertTrue(Path(out["saved"]).exists())
        self.assertEqual(self.s.plan["recommendations"][0]["field"], "main")

    def test_closed_loop_gate(self):
        self.s.state.update({"compare": [], "inspect": [{}]})
        out = self.log([self.rec()])
        self.assertEqual(out["status"], "rejected")
        self.assertTrue(any("compare_bsd_vs_afm_residuals" in p for p in out["problems"]))
        self.assertTrue(any("inspect_roi_crop" in p for p in out["problems"]))

    def test_coordinates_outside_every_field(self):
        out = self.log([self.rec(x_um=-9999.0)])
        self.assertEqual(out["status"], "rejected")
        self.assertTrue(any("outside every field" in p for p in out["problems"]))

    def test_explicit_wrong_field(self):
        out = self.log([self.rec(field="survey")])
        self.assertEqual(out["status"], "rejected")
        self.assertTrue(any("outside field survey" in p for p in out["problems"]))
        out = self.log([self.rec(field="nope")])
        self.assertTrue(any("unknown field" in p for p in out["problems"]))

    def test_modality_fov_limits(self):
        for mod, fov in (("high_res_afm", 150.0), ("fire", 0.05), ("eds_spectrum_imaging", 0.5)):
            with self.subTest(modality=mod, fov=fov):
                out = self.log([self.rec(modality=mod, fov_um=fov)])
                self.assertEqual(out["status"], "rejected")
                self.assertTrue(any("fov_um" in p for p in out["problems"]))

    def test_ranks_uncertainty_justification(self):
        out = self.log([self.rec(rank=1), self.rec(rank=3)])
        self.assertTrue(any("ranks must be" in p for p in out["problems"]))
        out = self.log([self.rec(uncertainty=1.5)])
        self.assertTrue(any("uncertainty" in p for p in out["problems"]))
        out = self.log([self.rec(justification="too short")])
        self.assertTrue(any("justification" in p for p in out["problems"]))

    def test_evidence_normalisation(self):
        ne = self.s.normalize_evidence
        self.assertEqual(ne("AFM trace"), (None, "afm_trace"))
        self.assertEqual(ne("main eds Zn"), ("main", "eds_Zn"))
        self.assertEqual(ne("EDS spectrum (Si escape check)"), (None, "eds_spectrum"))
        self.assertEqual(ne("survey se"), ("survey", "se"))
        self.assertEqual(ne("made-up channel"), (None, None))
        out = self.log([self.rec(evidence_channels=["AFM trace", "main eds Zn", "made-up channel"])])
        self.assertEqual(out["status"], "accepted")
        self.assertTrue(any("made-up channel" in w for w in out["warnings"]))
        self.assertEqual(self.s.plan["recommendations"][0]["evidence_channels_normalized"], ["afm_trace", "main:eds_Zn"])
        out = self.log([self.rec(evidence_channels=["made-up channel"])])
        self.assertEqual(out["status"], "rejected")

    def test_box_outside_field_warns(self):
        b = self.main_b
        out = self.log([self.rec(x_um=b[1] - 1.0, fov_um=6.0)])
        self.assertEqual(out["status"], "accepted")
        self.assertTrue(any("extends outside main on x+" in w for w in out["warnings"]), out["warnings"])

    def test_input_is_not_mutated(self):
        recs = [self.rec(evidence_channels=["AFM trace"])]
        before = json.dumps(recs, sort_keys=True)
        self.log(recs)
        self.assertEqual(json.dumps(recs, sort_keys=True), before)
        self.assertNotIn("field", recs[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
