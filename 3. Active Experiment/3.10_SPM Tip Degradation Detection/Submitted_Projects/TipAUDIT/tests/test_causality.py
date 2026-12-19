"""No peeking: a detector's output at line y may depend only on lines 0..y.

    .\\py.cmd -m unittest discover -s tests -v

How the check works (organizers' harness.audit_causality): the scan is replayed up to
a cut line while every LATER line is replaced by a decoy. A causal, deterministic
detector must give bit-identical outputs up to the cut. If any output changes, the
detector used future lines and the test fails.

test_audit_catches_a_peeking_detector proves the check has teeth: a detector that does
look ahead is caught.

Every detector we intend to submit must be listed in OUR_DETECTORS.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import detectors, features, paths  # noqa: F401
from evaluation import harness
from evaluation.reference_detectors import PeekingDetector

OUR_DETECTORS = [
    detectors.TraceRetraceDetector,
    detectors.SharpnessDetector,
    detectors.LineChangeDetector,
    detectors.AlwaysAtLineDetector,
    detectors.SpikeDetector,
    detectors.CnnOnlyDetector,
    detectors.CombinedDetector,
]

N_LINES, N_COLUMNS = 320, 256
INFO = {"scan_id": "unit", "pixel_size_nm": 1.0, "fov_nm": [256.0, 320.0],
        "nominal_R0_nm": 2.0, "nominal_alpha_deg": 15.0,
        "n_lines": N_LINES, "n_columns": N_COLUMNS, "scan_angle_deg": 0}
CUTS = (40, 150, 151, 300)


def fake_scan(seed=0):
    """Bumps on a tilted background, with noise; rows blur after line 180."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:N_LINES, 0:N_COLUMNS]
    surface = 0.01 * x + 0.005 * y
    for _ in range(60):
        cx, cy = rng.uniform(0, N_COLUMNS), rng.uniform(0, N_LINES)
        surface = surface + 8.0 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 20.0)
    surface[180:] = 0.5 * (surface[180:] + np.roll(surface[180:], 3, axis=1))
    trace = surface + 0.05 * rng.standard_normal(surface.shape)
    retrace = surface + 0.05 * rng.standard_normal(surface.shape)
    return trace.astype(np.float32), retrace.astype(np.float32)


class FutureMeanDetector:
    """Deliberately broken: reaches the rows after the current one."""

    def __init__(self, info):
        pass

    def step(self, y, row_trace, row_retrace):
        image = row_trace.base  # only exists when the harness leaks the full image
        value = float(np.mean(image[y + 1:])) if y + 1 < image.shape[0] else 0.0
        p_deg = 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))
        return p_deg, detectors.even_class_probs(p_deg)


class CausalityTests(unittest.TestCase):
    def test_our_detectors_do_not_use_future_lines(self):
        trace, retrace = fake_scan()
        for factory in OUR_DETECTORS:
            with self.subTest(detector=factory.__name__):
                reference = harness.run_scan(factory, trace, retrace, INFO)
                harness.audit_causality(factory, trace, retrace, INFO, reference, CUTS)

    def test_outputs_are_valid_and_start_at_zero(self):
        trace, retrace = fake_scan(1)
        for factory in OUR_DETECTORS:
            with self.subTest(detector=factory.__name__):
                result = harness.run_scan(factory, trace, retrace, INFO)
                first_possible = detectors.first_possible_onset(N_LINES)
                # No alarm is possible before the first line an onset can occur on.
                if factory is not detectors.AlwaysAtLineDetector:
                    self.assertTrue(np.all(result["p_deg"][:first_possible] == 0.0))
                self.assertTrue(np.all(result["p_deg"] < 1.0)
                                or factory is detectors.AlwaysAtLineDetector)

    def test_audit_catches_a_peeking_detector(self):
        trace, retrace = fake_scan(2)
        for factory in (FutureMeanDetector, PeekingDetector):
            with self.subTest(detector=factory.__name__):
                reference = harness.run_scan(factory, trace, retrace, INFO, leak=True)
                with self.assertRaises(harness.CausalityError):
                    harness.audit_causality(factory, trace, retrace, INFO, reference, CUTS,
                                            leak=True)

    def test_features_do_not_use_future_lines(self):
        """Features of lines 0..k must be identical whether or not later lines exist,
        and whatever those later lines contain."""
        trace, retrace = fake_scan(4)
        full = features.scan_features(trace, retrace)
        self.assertEqual(full.shape, (N_LINES, len(features.FEATURE_NAMES)))
        self.assertTrue(np.isfinite(full).all())
        for cut in CUTS:
            head = features.scan_features(trace[:cut + 1], retrace[:cut + 1])
            np.testing.assert_array_equal(head, full[:cut + 1])
            decoy_trace, decoy_retrace = harness.decoy_after(trace, retrace, cut, seed=0)
            decoy = features.scan_features(decoy_trace, decoy_retrace)
            np.testing.assert_array_equal(decoy[:cut + 1], full[:cut + 1])
            self.assertFalse(np.array_equal(decoy[cut + 1:], full[cut + 1:]))

    def test_real_harness_never_hands_out_the_full_image(self):
        trace, retrace = fake_scan(3)
        stream = harness.LineStream(trace, retrace)
        _, row_trace, row_retrace = stream.next_line()
        for row in (row_trace, row_retrace):
            self.assertIsNone(row.base)
            self.assertFalse(row.flags.writeable)


if __name__ == "__main__":
    unittest.main()
