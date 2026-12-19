"""Run directly, with one optional --break-* flag, or via unittest discovery.

--break-causality  the harness hands out lines as views into the full image
--break-latency    premature triggers are scored as valid detections
--break-far        threshold calibration lets one extra clean scan trigger
--break-radius     radius RMSE is taken over the whole scan, not from onset

The grey_opening comparison needs SciPy and is skipped without it. Tests
that image a surface need the promoted digital twin (code/simulator).
"""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    from scipy.ndimage import grey_opening
except ImportError:
    grey_opening = None

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from evaluation import baseline, harness, metrics, score
from evaluation.reference_detectors import NullDetector, PeekingDetector

try:
    from simulator import tips, twin
except ImportError:  # staged copy: borrow the promoted simulator
    for parent in HERE.parents:
        if (parent / "code/simulator/twin.py").is_file():
            sys.path.append(str(parent / "code"))
            break
    try:
        from simulator import tips, twin
    except ImportError:
        tips = twin = None

INFO = {"scan_id": "unit", "pixel_size_nm": 1.0, "nominal_R0_nm": 2.0,
        "nominal_alpha_deg": 15.0}


def even(p):
    probs = np.full(5, p / 4)
    probs[0] = 1 - p
    return probs


class RunningMean:
    """Causal and deterministic: p follows the mean of the lines seen so far."""

    def __init__(self, info):
        self.total, self.count = 0.0, 0

    def step(self, y, row_trace, row_retrace):
        self.total += float(np.mean(row_trace)) + float(np.mean(row_retrace))
        self.count += 2
        p = 1 / (1 + np.exp(-self.total / self.count))
        return p, even(p)


class Dice:
    """Not repeatable: a different answer on every construction."""

    draws = np.random.default_rng(0)

    def __init__(self, info):
        pass

    def step(self, y, row_trace, row_retrace):
        p = float(Dice.draws.uniform())
        return p, even(p)


def frame(seed=0, shape=(40, 32)):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=shape).astype(np.float32),
            rng.normal(size=shape).astype(np.float32))


def ridges(shape=(400, 256), height=12.0, period=32, width=6):
    """Flat-topped ridges along the slow axis, with sharp edges."""
    surface = np.zeros(shape)
    surface[:, (np.arange(shape[1]) % period) < width] = height
    return surface


class MetricTests(unittest.TestCase):
    def test_predicted_onset_is_first_line_at_or_above_tau(self):
        p = [0.1, 0.5, 0.2, 0.9]
        self.assertEqual(metrics.predicted_onset(p, 0.5), 1)
        self.assertEqual(metrics.predicted_onset(p, 0.51), 3)
        self.assertEqual(metrics.predicted_onset(p, 0.95), -1)

    def test_latency_penalises_missed_and_premature_triggers(self):
        self.assertEqual(metrics.latency(310, 300, 1024), (10, "valid"))
        self.assertEqual(metrics.latency(300, 300, 1024), (0, "valid"))
        self.assertEqual(metrics.latency(-1, 300, 1024), (724, "missed"))
        self.assertEqual(metrics.latency(299, 300, 1024), (724, "premature"))
        with self.assertRaises(ValueError):
            metrics.latency(5, -1, 1024)

    def test_threshold_meets_the_false_alarm_target_and_is_the_smallest(self):
        ten = [0.1, 0.7, 0.3, 0.2, 0.05, 0.6, 0.4, 0.0, 0.33, 0.21]
        tau = metrics.calibrate_threshold(ten, 0.05)
        self.assertEqual(metrics.false_alarm_rate(ten, tau), 0.0)
        self.assertGreater(metrics.false_alarm_rate(ten, 0.7), 0.05)
        self.assertEqual(tau, np.nextafter(0.7, 1))
        thirty = np.linspace(0.01, 0.9, 30)
        tau = metrics.calibrate_threshold(thirty, 0.05)  # one of 30 may trigger
        self.assertAlmostEqual(metrics.false_alarm_rate(thirty, tau), 1 / 30)
        self.assertGreater(metrics.false_alarm_rate(thirty, thirty[-2]), 0.05)

    def test_macro_f1_matches_a_hand_count(self):
        truth = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
        guess = [0, 1, 1, 1, 2, 0, 0, 0, 4, 4]
        # F1: class 0 = 2*1/(4+2), 1 = 2*2/(3+2), 2 = 2*1/(1+2), 3 = 0, 4 = 1
        expected = (1 / 3 + 0.8 + 2 / 3 + 0 + 1) / 5
        self.assertAlmostEqual(metrics.macro_f1(truth, guess), expected)
        self.assertEqual(metrics.macro_f1([0, 1], [0, 1]), 2 / 5)  # absent classes count as 0

    def test_predicted_class_is_clean_exactly_when_nothing_triggered(self):
        probs = [0.9, 0.01, 0.02, 0.06, 0.01]
        self.assertEqual(metrics.predicted_class(-1, probs), 0)
        self.assertEqual(metrics.predicted_class(17, probs), 3)

    def test_radius_rmse_uses_lines_from_onset_only(self):
        truth = np.array([2, 2, 2, 10, 20, 30], dtype=float)
        guess = np.array([99, 99, 99, 12, 20, 27], dtype=float)
        self.assertAlmostEqual(metrics.radius_rmse(guess, truth, 3),
                               np.sqrt((4 + 0 + 9) / 3))
        with self.assertRaises(ValueError):
            metrics.radius_rmse(guess, truth, -1)

    def test_surface_rmse_ignores_offset_and_lines_before_onset(self):
        rng = np.random.default_rng(1)
        truth = rng.normal(size=(12, 9))
        error = rng.normal(size=(12, 9))
        guess = truth + error
        tail = error[5:] - error[5:].mean()
        expected = np.sqrt(np.mean(tail ** 2))
        self.assertAlmostEqual(metrics.surface_rmse(guess, truth, 5), expected)
        shifted = guess + 7.5
        shifted[:5] = 1e6
        self.assertAlmostEqual(metrics.surface_rmse(shifted, truth, 5), expected)

    def test_score_scans_aggregates_every_metric(self):
        def scan(name, cls, onset, trigger, guess, **extra):
            p = np.zeros(100)
            if trigger >= 0:
                p[trigger:] = 0.8
            probs = np.full(5, 0.05)
            probs[guess] = 0.8
            return dict(scan_id=name, degradation_class=cls, onset_line=onset,
                        n_lines=100, p_deg=p, final_class_probs=probs, **extra)
        scans = [scan("a", 0, -1, -1, 0), scan("b", 0, -1, 40, 2),
                 scan("c", 1, 50, 60, 1, radius_rmse=3.0, surface_rmse=1.0),
                 scan("d", 2, 20, 10, 2, radius_rmse=5.0, surface_rmse=2.0),
                 scan("e", 3, 70, -1, 3, surface_rmse=4.0),
                 scan("f", 4, 30, 30, 1, radius_rmse=100.0, surface_rmse=5.0)]
        report = metrics.score_scans(scans, 0.5)
        self.assertEqual(report["false_alarm_rate_clean"], 0.5)
        self.assertFalse(report["meets_far_target"])
        self.assertEqual(report["trigger_outcomes_degraded"],
                         {"valid": 2, "premature": 1, "missed": 1})
        self.assertEqual(report["latency_lines"]["mean"], (10 + 80 + 30 + 0) / 4)
        self.assertEqual(report["latency_lines"]["median"], 20.0)
        self.assertEqual(report["radius_rmse_nm_classes_1_2"], {"n": 2, "mean": 4.0, "median": 4.0})
        self.assertEqual(report["surface_rmse_nm_degraded"]["mean"], 3.0)
        # predicted classes: a 0, b 2, c 1, d 2, e 0 (no trigger), f 1
        self.assertEqual(report["confusion_true_by_predicted"][3], [1, 0, 0, 0, 0])
        self.assertAlmostEqual(report["macro_f1"], (0.5 + 2 / 3 + 2 / 3 + 0 + 0) / 5)


class HarnessTests(unittest.TestCase):
    def test_lines_arrive_in_order_as_detached_read_only_copies(self):
        trace, retrace = frame()
        stream = harness.LineStream(trace, retrace)
        for expected in range(trace.shape[0]):
            y, a, b = stream.next_line()
            self.assertEqual(y, expected)
            np.testing.assert_array_equal(a, trace[y])
            np.testing.assert_array_equal(b, retrace[y])
            for row in (a, b):
                self.assertIsNone(row.base)
                self.assertFalse(row.flags.writeable)
        with self.assertRaises(IndexError):
            stream.next_line()

    def test_scan_description_hides_labels_and_seeds(self):
        entry = dict(INFO, degradation_class=3, onset_line=400, seed=1, tip_seed=2,
                     tip_params={}, first_observable_line=5, sha256="x", file="f.npz")
        info = harness.public_info(entry, (40, 32))
        self.assertEqual(set(info), set(INFO) | {"n_lines", "n_columns"})

    def test_causal_detector_passes_the_audit(self):
        trace, retrace = frame()
        reference = harness.run_scan(RunningMean, trace, retrace, INFO)
        harness.audit_causality(RunningMean, trace, retrace, INFO, reference, [3, 20, 38])

    def test_decoy_changes_every_later_line_and_no_earlier_one(self):
        trace, retrace = frame()
        for channel, decoy in zip((trace, retrace), harness.decoy_after(trace, retrace, 17, 0)):
            np.testing.assert_array_equal(decoy[:18], channel[:18])
            self.assertTrue((decoy[18:] != channel[18:]).any(axis=1).all())

    def test_peeking_detector_finds_no_future_lines(self):
        trace, retrace = frame()
        made = []

        def factory(info):
            made.append(PeekingDetector(info))
            return made[-1]
        reference = harness.run_scan(factory, trace, retrace, INFO)
        harness.audit_causality(factory, trace, retrace, INFO, reference, [10, 25])
        self.assertFalse(any(detector.peeked for detector in made))

    def test_audit_rejects_a_detector_that_reads_ahead(self):
        trace, retrace = frame()
        reference = harness.run_scan(PeekingDetector, trace, retrace, INFO, leak=True)
        with self.assertRaisesRegex(harness.CausalityError, "future lines"):
            harness.audit_causality(PeekingDetector, trace, retrace, INFO, reference,
                                    [10], leak=True)

    def test_audit_reports_an_unrepeatable_detector_separately(self):
        trace, retrace = frame()
        reference = harness.run_scan(Dice, trace, retrace, INFO)
        with self.assertRaisesRegex(harness.ProtocolError, "deterministic"):
            harness.audit_causality(Dice, trace, retrace, INFO, reference, [10])

    def test_invalid_step_outputs_are_rejected(self):
        trace, retrace = frame()
        bad = [lambda: (1.2, even(0.5)), lambda: (float("nan"), even(0.5)),
               lambda: (0.5, [0.5, 0.5]), lambda: (0.5, [0.6, 0.6, 0, 0, -0.2]),
               lambda: (0.5, [0.5, 0.2, 0.1, 0.1, 0.0]), lambda: 0.5]
        for answer in bad:
            class Wrong:
                def __init__(self, info):
                    pass

                def step(self, y, a, b, answer=answer):
                    return answer()
            with self.assertRaises(harness.ProtocolError):
                harness.run_scan(Wrong, trace, retrace, INFO)

    def test_invalid_reconstructions_are_rejected(self):
        trace, retrace = frame()
        for outputs in ({"surface": np.zeros((3, 3))},
                        {"tip_radius_per_line": np.full(40, np.nan)},
                        {"tip_radius_per_line": np.zeros(40)}, [1, 2]):
            class Wrong(NullDetector):
                def finalize(self, outputs=outputs):
                    return outputs
            with self.assertRaises(harness.ProtocolError):
                harness.run_scan(Wrong, trace, retrace, INFO)


class BaselineTests(unittest.TestCase):
    def test_opening_matches_definition(self):
        rng = np.random.default_rng(2)
        z = rng.normal(size=60).cumsum()
        element = baseline.cap_profile(6.0, 1.0)
        half = len(element) // 2
        eroded = np.array([min(z[x + u] - element[u + half] for u in range(-half, half + 1)
                               if 0 <= x + u < z.size) for x in range(z.size)])
        opened = np.array([max(eroded[x - u] + element[u + half] for u in range(-half, half + 1)
                               if 0 <= x - u < z.size) for x in range(z.size)])
        np.testing.assert_allclose(baseline.opening_1d(z, element), opened, atol=1e-12)
        self.assertTrue((baseline.opening_1d(z, element) <= z + 1e-12).all())

    @unittest.skipIf(grey_opening is None, "SciPy is not installed")
    def test_opening_matches_scipy_away_from_the_ends(self):
        rng = np.random.default_rng(3)
        z = rng.normal(size=200).cumsum()
        element = baseline.cap_profile(9.0, 1.0)
        half = len(element) // 2
        ours = baseline.opening_1d(z, element)
        np.testing.assert_allclose(ours[2 * half:-2 * half],
                                   grey_opening(z, structure=element)[2 * half:-2 * half],
                                   atol=1e-12)

    def test_isotonic_fit_is_monotone_and_keeps_the_mean(self):
        values = np.array([1.0, 3.0, 2.0, 2.0, 5.0, 4.0])
        fit = baseline.isotonic_increasing(values)
        np.testing.assert_allclose(fit, [1, 7 / 3, 7 / 3, 7 / 3, 4.5, 4.5])

    @unittest.skipIf(twin is None, "the digital twin is not importable")
    def test_apparent_radius_follows_the_tip_radius(self):
        for pitch in (1.0, 5.0):
            surface = ridges((8, 512), period=64 if pitch == 1 else 32, width=8)
            seen = []
            for radius in (2.0, 12.0, 30.0):
                tip = [tips.TipState(radius_nm=radius)] * 8
                image = twin.dilate_rows(surface, tip, pitch)
                seen.append(np.exp(baseline.apparent_log_radius(image[4], image[4], pitch)))
            self.assertLess(seen[0], 5.0)
            self.assertTrue(0.6 * 12 < seen[1] < 1.6 * 12, seen)
            self.assertTrue(0.6 * 30 < seen[2] < 1.6 * 30, seen)

    @unittest.skipIf(twin is None, "the digital twin is not importable")
    def test_erosion_brackets_the_surface_and_undoes_dilation_at_contacts(self):
        rng = np.random.default_rng(4)
        surface = rng.uniform(0, 8, (30, 36))
        radii = np.array([2.0] * 12 + [9.0] * 18)
        schedule = [tips.TipState(radius_nm=r) for r in radii]
        image = twin.dilate_rows(surface, schedule, 1.0).astype(np.float64)
        eroded = baseline.erode_rows(image, radii, 1.0, 8.0)
        self.assertTrue((eroded >= surface - 1e-5).all())
        self.assertTrue((eroded <= image + 1e-12).all())
        again = twin.dilate_rows(eroded, schedule, 1.0)
        np.testing.assert_allclose(again, image, atol=1e-4)  # same image, so a valid surface

    @unittest.skipIf(twin is None, "the digital twin is not importable")
    def test_baseline_flags_a_fracture_after_its_onset_and_passes_the_audit(self):
        surface = ridges()
        onset = 230
        schedule = tips.tip_schedule("abrupt_fracture", onset, n_lines=400, radius_nm=25.0)
        scan = twin.simulate_scan(surface, schedule, 1.0, seed=5)
        result = harness.run_scan(baseline.BaselineDetector, scan["height_trace"],
                                  scan["height_retrace"], INFO)
        harness.audit_causality(baseline.BaselineDetector, scan["height_trace"],
                                scan["height_retrace"], INFO, result, [150, 300])
        trigger = metrics.predicted_onset(result["p_deg"], 0.5)
        self.assertEqual(metrics.latency(trigger, onset, 400)[1], "valid")
        self.assertLess(trigger - onset, 96)
        radius = result["outputs"]["tip_radius_per_line"]
        self.assertTrue((radius[:100] == 2.0).all())
        truth = tips.radius_per_line(schedule)
        self.assertLess(metrics.radius_rmse(radius, truth, onset),
                        metrics.radius_rmse(np.full(400, 2.0), truth, onset))
        clean = twin.simulate_scan(surface, tips.tip_schedule("clean", n_lines=400), 1.0, seed=5)
        quiet = harness.run_scan(baseline.BaselineDetector, clean["height_trace"],
                                 clean["height_retrace"], INFO)
        self.assertEqual(metrics.predicted_onset(quiet["p_deg"], 0.5), -1)


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        entries = []
        for i, (cls, onset) in enumerate(((0, -1), (2, 20), (1, 12))):
            trace, retrace = frame(i)
            if onset >= 0:
                trace[onset:] += 4.0
                retrace[onset:] += 4.0
            name = f"scan_unit_{i:03d}"
            np.savez(root / (name + ".npz"), height_trace=trace, height_retrace=retrace,
                     true_surface=trace, tip_radius_per_line=np.full(40, 2.0, np.float32))
            entries.append(dict(INFO, scan_id=name, file=name + ".npz",
                                degradation_class=cls, onset_line=onset))
        self.manifest = root / "manifest.json"
        self.manifest.write_text(json.dumps(entries))
        self.root = root

    def tearDown(self):
        self.folder.cleanup()

    def call(self, *arguments):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            score.main([str(a) for a in arguments])
        return out.getvalue()

    def test_run_calibrate_score_round_trip(self):
        pred = self.root / "pred"
        common = ("--scans", self.root, "--manifest", self.manifest, "--out", pred)
        self.call("run", "--detector", "evaluation.reference_detectors:PeekingDetector", *common)
        self.assertEqual(json.loads((pred / "run.json").read_text())["causality_audit"], "passed")
        tau = json.loads(self.call("calibrate", "--pred", pred, "--labels", self.manifest))
        self.assertEqual(tau["false_alarm_rate_clean"], 0.0)
        report = json.loads(self.call("score", "--pred", pred, "--labels", self.manifest,
                                      "--truth", self.root, "--tau", tau["tau"]))
        self.assertEqual(report["n_scans"], 3)
        self.assertEqual(report["trigger_outcomes_degraded"]["valid"], 2)
        self.assertEqual(report["radius_rmse_nm_classes_1_2"]["mean"], 0.0)  # default R0

    def test_leaking_run_is_stopped_by_the_audit(self):
        with self.assertRaises(harness.CausalityError):
            self.call("run", "--detector", "evaluation.reference_detectors:PeekingDetector",
                      "--scans", self.root, "--manifest", self.manifest,
                      "--out", self.root / "leak", "--break-causality")
        self.assertFalse((self.root / "leak" / "run.json").exists())


def _broken(flag):
    """Return (object, attribute, faulty replacement) for a --break-* flag."""
    if flag == "--break-causality":
        def next_line(self):
            y = self._next
            if y >= self.shape[0]:
                raise IndexError("the scan has no more lines")
            self._next += 1
            return y, self._trace[y], self._retrace[y]
        return harness.LineStream, "next_line", next_line
    if flag == "--break-latency":
        def latency(onset_predicted, onset_true, n_lines):
            if onset_predicted < 0:
                return n_lines - onset_true, "missed"
            return abs(onset_predicted - onset_true), "valid"
        return metrics, "latency", latency
    if flag == "--break-far":
        def calibrate_threshold(peaks, target_far=0.05):
            return float(np.sort(np.asarray(peaks, dtype=np.float64))[-1])
        return metrics, "calibrate_threshold", calibrate_threshold
    original = metrics.radius_rmse
    return metrics, "radius_rmse", lambda predicted, truth, onset: original(predicted, truth, 0)


if __name__ == "__main__":
    known = ("--break-causality", "--break-latency", "--break-far", "--break-radius")
    flags = [a for a in sys.argv if a in known]
    if flags:
        sys.argv.remove(flags[0])
        with patch.object(*_broken(flags[0])):
            unittest.main()
    else:
        unittest.main()
