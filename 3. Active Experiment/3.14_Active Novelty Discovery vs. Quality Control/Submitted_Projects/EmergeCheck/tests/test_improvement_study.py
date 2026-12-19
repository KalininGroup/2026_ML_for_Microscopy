import unittest
from types import SimpleNamespace

import numpy as np

from micnovelty.agent import run_policy
from micnovelty.improvement_features import observation_features, quality_width, switching_center
from micnovelty.improvement_study import qc_gates
from micnovelty.models import NoveltyModel
from micnovelty.signals import CycleGeometry


class ImprovementFeatureTests(unittest.TestCase):
    def test_single_cycle_closure_and_missing_intercycle_residual(self):
        voltage = np.r_[np.linspace(2, -2, 9), np.linspace(-1.5, 2, 8)]
        geometry = CycleGeometry(voltage, allow_single_peak_cycle=True)
        signal = np.tanh(voltage)
        closed = observation_features(geometry, signal, variant="closure")
        drift = observation_features(geometry, signal + np.linspace(0, 1, len(signal)), variant="closure")
        base = quality_width(False, None)
        self.assertEqual(closed[base], 1)
        self.assertAlmostEqual(closed[base + 1], 0.)
        self.assertGreater(drift[base + 1], .1)
        self.assertEqual(observation_features(geometry, signal, variant="cycle_residual")[base], 0)

    def test_multicycle_residual_leaves_reference_geometry_unchanged(self):
        cycle = np.r_[np.linspace(-2, 2, 9), np.linspace(1.5, -1.5, 7)]
        voltage = np.r_[-1.5, cycle, cycle, -2., -1.5]
        geometry = CycleGeometry(voltage)
        signal = np.tanh(voltage)
        cube = np.broadcast_to(signal, (3, 3, len(signal))).copy()
        before = geometry.reference_regions(cube)[0]
        switch = geometry.switching_reference(cube)[0]
        y = signal + np.linspace(0, 1, len(voltage))
        for variant in ("closure", "voltage", "cycle_residual"):
            features = observation_features(geometry, y, variant=variant, center=True)
            self.assertEqual(features[quality_width(False, None)], 1)
            self.assertTrue(np.isfinite(features[:-1]).all())
        np.testing.assert_array_equal(geometry.reference_regions(cube)[0], before)
        np.testing.assert_array_equal(geometry.switching_reference(cube)[0], switch)

    def test_ambiguous_crossings_keep_the_opening_percentile(self):
        bias = np.linspace(-2., 2., 33)[None, :]
        clear = np.tanh(9. * (bias - .65))
        noisy = np.sin(7. * bias)
        self.assertGreater(switching_center(bias, clear, clear), .25)
        self.assertTrue(np.isnan(switching_center(bias, clear, noisy)))
        reference = np.repeat(np.linspace(0., 1., 12)[:, None], 6, axis=1)
        opening = NoveltyModel(reference[:, :5], reference[:, :5], "opening")
        joint = NoveltyModel(reference, reference, "opening_center")
        observed = np.array([[.65, .65, .65, .24, .10, np.nan]])
        np.testing.assert_array_equal(joint.percentile(observed), opening.percentile(observed[:, :5]))

    def test_qc_gate_requires_retention_and_held_out_drift(self):
        variants = {"previous": (.74, .95), "pass": (.59, .92), "loss": (.40, .80), "miss": (.65, .95)}
        rows = [{"quality_variant": name, "preset": "PTO_BEPS_1d7um", "family": "drift_step",
                 "artifact_accepted_rate": values[0], "valid_reading_retention": values[1],
                 "candidate_retention": values[1]} for name, values in variants.items()]
        self.assertEqual([r["quality_variant"] for r in qc_gates(rows, variants) if r["eligible"]], ["pass"])

    def test_weighted_diverse_policy_uses_only_the_acquisition_interface(self):
        class Scope:
            def scan_image(self, name):
                if name != "image":
                    raise AssertionError("The agent requested a hidden channel")
                return np.zeros((9, 9))

            def spectroscopy(self, x, y, units):
                return np.array([0., 1.]), np.array([x, y])

        def scorer(_voltage, response, _key):
            return (.90 if int(response.sum()) % 2 else .10), .94, np.zeros(8)

        trace = run_policy(Scope(), SimpleNamespace(roughness_limit=.5), "gp_qc", 13, budget=20,
                           max_repeats=0, scorer=scorer, diversity=True, quality_weighted=True)
        self.assertEqual(len({(r["row"], r["col"]) for r in trace}), 20)
        self.assertEqual([r["call"] for r in trace if r["strategy"] == "coverage"], [16, 20])
        self.assertEqual({r["accepted"] for r in trace}, {True, False})
