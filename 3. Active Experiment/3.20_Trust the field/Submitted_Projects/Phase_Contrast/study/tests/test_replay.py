"""Deterministic numerical tests only. No public recordings or random scientific draws."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from holography import fixtures, inputs, scalar, starter
from holography.integrity import numeric, verify_models
from holography.motion.diagnostic import VIEWS, diagnose, known_target
from holography.reference.check import inspector
from holography.reference import luo
from holography.score import score, summary
from holography.stopping import controller


class ScalarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = fixtures.example("default")
        cls.r = scalar.compare(cls.x)

    def test_all_named_methods_and_paid_looks(self):
        self.assertEqual(len(self.r), 26)
        for name, r in self.r.items():
            self.assertEqual(len(r.history), r.pairs)
            row = r.record()
            self.assertEqual(row["total_frames"], 2*r.pairs)
            self.assertEqual(row["object_frames"], row["reference_frames"])
            self.assertAlmostEqual(row["object_counts_per_pixel"], self.x[:r.pairs, 0].mean((1, 2)).sum())
            self.assertAlmostEqual(row["reference_counts_per_pixel"], self.x[:r.pairs, 1].mean((1, 2)).sum())
            self.assertEqual(r.issue, row["contrast_rad"] is not None)
            if r.issue:
                self.assertIn(r.pairs, scalar.REPORT_LOOKS)

    def test_fixed_4_8_16_match_starter_and_summed_measurements(self):
        for n in (4, 8, 16):
            obs = [starter.reconstruct(*p) for p in self.x[:n]]
            a = self.r[f"arithmetic{n}"]
            q = starter.estimate([x.phase for x in obs], [x.visibility for x in obs])
            self.assertAlmostEqual(a.estimate, q["estimate_rad"], places=12)
            self.assertAlmostEqual(a.width, 2*q["half_width_rad"], places=12)
            pooled = starter.reconstruct(*self.x[:n].sum(0)).phase
            np.testing.assert_allclose(self.r[f"pooled{n}"].image, pooled, atol=1e-12)
            for family in ("arithmetic", "pooled", "weighted"):
                result = self.r[f"{family}{n}"]
                self.assertTrue(result.issue)
                self.assertEqual(result.pairs, n)

    def test_information_availability_and_width(self):
        self.assertFalse(self.r["wait"].issue)
        self.assertFalse(self.r["compact"].issue)
        self.assertIsNone(self.r["wait"].record()["width_rad"])
        q = self.r["projection48"]
        self.assertEqual((q.issue, q.pairs), (True, 16))
        self.assertAlmostEqual(q.history[-1], 57.1101551169, places=7)
        self.assertAlmostEqual(q.estimate, -.526274772239, places=9)
        self.assertEqual(q.width, .060)
        self.assertEqual(self.r["boost"].pairs, 14)
        bright = fixtures.example("bright")[0]
        self.assertEqual(scalar.replay(bright, "wait").pairs, 16)
        self.assertEqual(scalar.replay(bright, "projection48").pairs, 8)

    def test_nothing_after_terminal_pair_is_requested(self):
        for name, record in self.r.items():
            def stream():
                yield from self.x[:record.pairs]
                raise RuntimeError("Unpaid observation")
            v = scalar.replay(stream(), name)
            self.assertEqual(v.pairs, record.pairs)
            np.testing.assert_array_equal(v.image, record.image)

    def test_late_recovery_is_unobservable_from_shared_prefix(self):
        a = fixtures.example("steady")[0]
        b = fixtures.example("recovery")[0]
        np.testing.assert_array_equal(a[:8], b[:8])
        for method in ("compact", "projection48", "union"):
            aa = scalar.replay(a, method)
            bb = scalar.replay(b, method)
            self.assertEqual(aa.record(), bb.record())
            self.assertEqual((aa.pairs, aa.issue), (4, False))
        self.assertFalse(scalar.replay(a, "wait").issue)
        self.assertTrue(scalar.replay(b, "wait").issue)

    def test_same_scalar_does_not_identify_specimen(self):
        total, a, b, ramp = fixtures.ambiguity()
        np.testing.assert_allclose(a + ramp, total, atol=1.e-12)
        np.testing.assert_allclose(b - ramp, total, atol=1.e-12)
        self.assertAlmostEqual(starter.measurement(b) - starter.measurement(a), .080, places=12)

    def test_rates_and_no_issued_denominator(self):
        refusal = scalar.evaluate(self.r["wait"], self.y)
        fixed = scalar.evaluate(self.r["weighted16"], self.y)
        r = summary([refusal])
        self.assertEqual(r["refused"], 1)
        self.assertIsNone(r["wrong_per_issue"])
        self.assertIsNone(r["coverage_per_issue"])
        self.assertIsNone(r["frames_per_issue"])
        self.assertIsNone(r["width_rad"])
        self.assertEqual(r["wrong_per_attempt"], 0)
        self.assertTrue(fixed["band_covers"])
        # Scalar contrast > .020 but < .030. This can be vulnerable without being wrong.
        altered = self.r["weighted16"].image + .025*(np.arange(128)-63.5)/64
        verdict = scalar.evaluate(self.r["weighted16"], altered)
        self.assertFalse(verdict["wrong"])
        self.assertTrue(verdict["vulnerable"])
        self.assertTrue(verdict["band_covers"])

    def test_malformed_or_short_sequences(self):
        with self.assertRaises(ValueError):
            scalar.replay(self.x[:3], "weighted4")
        with self.assertRaises(ValueError):
            scalar.replay(self.x, "unlisted")
        with self.assertRaises(ValueError):
            scalar.compare(self.x, ("wait", "wait"))
        for bad in (-1., .2, np.nan, np.inf):
            v = self.x.astype(float)
            v[0, 0, 3, 4] = bad
            with self.assertRaises(ValueError):
                scalar.replay(v, "weighted4")


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.truth = fixtures.example("moving")
        cls.out, cls.note = diagnose(cls.x, confirmed=True, ramp_bound_mrad=10)

    def test_no_tiles_ever_authorized(self):
        self.assertEqual(self.note["decision"], "withhold")
        self.assertEqual(self.note["authorized_tiles"], 0)
        self.assertFalse(self.out["approved_tiles"].any())
        self.assertEqual(self.note["total_frames"], 32)
        self.assertEqual(sorted(self.out["rank"].ravel()), list(range(1, 50)))
        self.assertTrue(self.note["meets_floor96"])
        self.assertEqual(self.out["rank"][3, 4], 47)

    def test_fixture_phase_gradients_and_upper_scores(self):
        self.assertAlmostEqual(float(self.out["log_error_score"][3, 4]), .2774096800, places=7)
        self.assertAlmostEqual(float(self.out["adaptive"][62, 79]), -.252422885, places=6)
        for k in VIEWS:
            np.testing.assert_allclose(self.out[k+"_gradient_yx"], np.stack(np.gradient(self.out[k])))
        labels = known_target(self.out, self.truth)
        self.assertEqual(int((labels["adaptive"] <= 1).sum()), 47)
        self.assertEqual(int((labels["weighted"] <= 1).sum()), 35)
        self.assertEqual(float(self.out["approved_tiles"].sum()), 0.0)

    def test_motion_rejects_missing_support(self):
        for confirm, bound in ((False, 0), (True, None), (True, -1), (True, 10.1), (True, np.nan)):
            with self.assertRaises(ValueError):
                diagnose(self.x, confirmed=confirm, ramp_bound_mrad=bound)
        with self.assertRaises(ValueError):
            diagnose(np.ones_like(self.x), confirmed=True, ramp_bound_mrad=0)


class InputTests(unittest.TestCase):
    def test_digest_changed_model(self):
        self.assertEqual(verify_models(), 7)
        with tempfile.TemporaryDirectory() as f:
            path = Path(f)
            (path/"x.json").write_text("{}")
            with self.assertRaises(ValueError):
                numeric(path, "x.json", {"x.json": "0"*64})

    def test_numpy_layout_and_rejections(self):
        x = fixtures.example("bright")[0]
        with tempfile.TemporaryDirectory() as f:
            p = Path(f)/"x.npy"
            np.save(p, x.astype("f4"), allow_pickle=False)
            np.testing.assert_equal(inputs.counts(p), x)
            with p.open("ab") as o:
                o.write(b"x")
            with self.assertRaises(ValueError):
                inputs.counts(p)
            for q in (np.asfortranarray(x), x[1:], np.array(["bad"])):
                np.save(p, q, allow_pickle=False)
                with self.assertRaises(ValueError):
                    inputs.counts(p)
            link = p.with_name("link.npy")
            link.symlink_to(p)
            with self.assertRaises(ValueError):
                inputs.counts(link)

    def test_batch_seals_predictions_before_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)/"scenes"
            fixtures.save_examples(d)
            (d/"index.csv").write_text("scene_id\ndefault\nbright\n")
            sequence = []
            estimate, truth = scalar.compare, inputs.target
            def run(*args):
                sequence.append("decide")
                return estimate(*args)
            def target(*args):
                sequence.append("grade")
                return truth(*args)
            with patch.object(scalar, "compare", side_effect=run), patch.object(inputs, "target", side_effect=target):
                report = score(d/"index.csv", ("wait", "weighted16", "projection48"))
            self.assertEqual(sequence, ["decide","decide","grade","grade"])
            self.assertEqual(report["methods"][0]["issued"], 1)
            self.assertEqual(report["methods"][1]["issued"], 2)
            (d/"counts/bright.npy").write_bytes((d/"counts/default.npy").read_bytes())
            with self.assertRaisesRegex(ValueError, "Repeated count"):
                score(d/"index.csv", ("wait",))
            for data in ("scene_id\n../bad\n", "bad\nx\n", "scene_id\nX\nx\n"):
                (d/"index.csv").write_text(data)
                with self.assertRaises(ValueError):
                    inputs.scenes(d/"index.csv")


class ReferenceTests(unittest.TestCase):
    def test_recorded_input_never_issues_and_detects_origin_change(self):
        y, x = np.indices((128,128))
        a = 90+22*np.cos(2*np.pi*28*x/128)
        b = 90+22*np.cos(2*np.pi*29*x/128)
        note = inspector(a, b, carrier=(0,28), radius=8)
        self.assertEqual(note["decision"], "withhold")
        self.assertIsNone(note["contrast_rad"])
        self.assertNotIn("diagnostic_contrast_rad", note["details"])
        self.assertIn("different_modal_peaks_keep_one_common_origin", note["warnings"])
        self.assertAlmostEqual(abs(note["details"]["separate_peak_ideal_ramp_rad"]), np.pi)
        self.assertEqual(note["new_exposures"], 0)
        with self.assertRaises(ValueError):
            inspector(a, b, carrier=(0,1), radius=8)

    def test_public_pair_math_without_external_data(self):
        y, x = np.indices((512,512))
        a = 91 + 22*np.cos(2*np.pi*(75*x+16*y)/512 + .1*np.sin(2*np.pi*y/512))
        rows, scales = luo.pair_readout(a, a, {"group":"synthetic", "exposure_label":"example"})
        self.assertEqual((len(rows),len(scales)), (33,4))
        self.assertTrue(all(z["decision"]=="withhold" for z in scales))
        self.assertEqual((scales[0]["ky"],scales[0]["kx"]), (16,75))
        self.assertAlmostEqual(rows[0]["change_rad"], 0., places=10)
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"manifest.json").write_text("{}")
            with self.assertRaises(ValueError):
                luo.manifest(Path(d))
