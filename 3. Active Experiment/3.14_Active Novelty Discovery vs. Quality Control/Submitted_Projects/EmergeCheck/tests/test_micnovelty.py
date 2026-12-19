"""Scientifically material invariants, exercisable on the bundled recordings."""

import unittest
from types import SimpleNamespace

import mexpsimu
import numpy as np

from micnovelty.agent import GaussianProcess, _matern, run_policy
from micnovelty.benchmark import Case, annotate_and_score
from micnovelty.signals import CycleGeometry
from micnovelty.simulator import ControlledMicroscope, PRESETS, distort, load_scene, persistent_mask


class SignalTests(unittest.TestCase):
    def test_same_bias_comparison_detects_shared_shift_between_cycles(self):
        scene = load_scene(PRESETS[0])
        g = scene.geometry
        signal = np.tanh(g.voltage / 3.0)
        shifted = signal + np.linspace(-0.5, 0.5, signal.size)
        base, drifted = (g.features(y, drift=True) for y in (signal, shifted))
        self.assertAlmostEqual(base[8], 0)
        self.assertGreater(drifted[8], 0.12)
        self.assertGreater(drifted[9], 0.9)
        self.assertEqual(len(base) - len(g.features(signal)), 2)

    def test_external_single_loop_compares_only_the_measured_overlap(self):
        voltage = np.r_[np.linspace(1, -1, 9), np.linspace(-.75, .75, 7)]
        with self.assertRaises(ValueError):
            CycleGeometry(voltage)
        geometry = CycleGeometry(voltage, allow_single_peak_cycle=True)
        self.assertEqual(len(geometry.cycles), 1)
        np.testing.assert_allclose(geometry.cycles[0][1][[0, -1]], [-1, .75])
        self.assertTrue(np.all(np.isfinite(geometry.features(voltage, drift=True))))

    def test_blind_drift_families_are_distinct_and_change_the_original(self):
        y = np.sin(np.linspace(0, 8 * np.pi, 192))
        step = distort(y, "drift_step", np.random.default_rng(314))
        smooth = distort(y, "drift_smooth", np.random.default_rng(314))
        self.assertFalse(np.allclose(step, smooth))
        self.assertGreater(np.linalg.norm(step - y), 1.)
        self.assertGreater(np.linalg.norm(smooth - y), 1.)

    def test_recorded_templates_have_distinct_lengths_and_expected_reference_masks(self):
        for preset, shape, cycles, regions in zip(PRESETS, [(65, 65, 192), (100, 100, 256),
                                                          (100, 100, 192)], [2, 7, 2], [2, 7, 6]):
            with self.subTest(preset=preset):
                scene = load_scene(preset)
                self.assertEqual(scene.cube.shape, shape)
                self.assertEqual(len(scene.geometry.cycles), cycles)
                self.assertEqual(scene.regions.max(), regions)
                np.testing.assert_array_equal(scene.response_mean, scene.cube.mean(axis=-1))
                y = scene.cube[5, 5].copy()
                self.assertTrue(np.isfinite(scene.geometry.features(y)).all())
                y[0] = np.nan
                self.assertIsNone(scene.geometry.features(y))

    def test_experiment_matches_by_pixel_and_attempt_across_action_orders(self):
        first, second = [], []
        base = mexpsimu.Microscope(PRESETS[0])
        a = ControlledMicroscope(PRESETS[0], "mixed", 314, first, base_scope=base)
        b = ControlledMicroscope(PRESETS[0], "mixed", 314, second, base_scope=base)
        row, col = np.argwhere(persistent_mask((65, 65), 314, PRESETS[0]))[0]
        ia, ja = a.spectroscopy(col, row, "px")
        b.spectroscopy(0, 0, "px")
        ib, jb = b.spectroscopy(col, row, "px")
        np.testing.assert_array_equal(ia, ib)
        np.testing.assert_array_equal(ja, jb)
        _, repeat = a.spectroscopy()
        self.assertFalse(np.array_equal(ja, repeat))
        self.assertEqual(first[-1][-1], "clipping")
        self.assertEqual(first[0], second[-1])
        self.assertEqual((base.position.row, base.position.col), (32, 32))


class PolicyTests(unittest.TestCase):
    def setUp(self):
        class PublicInstrument:
            def scan_image(self, channel):
                if channel != "image":
                    raise AssertionError("The primary policy requested a hidden channel")
                return np.zeros((9, 9))

            def spectroscopy(self, x, y, units):
                if units != "px":
                    raise AssertionError("The public instrument requires pixel coordinates")
                return np.array([float(x)]), np.array([float(y)])

        self.scope = PublicInstrument()
        self.models = SimpleNamespace(roughness_limit=1.0, repeat_prior=0.1,
                                      repeat_probability=lambda q, n: 0.99)

    def test_persistent_ambiguous_measurements_do_not_become_discoveries(self):
        def ambiguous(voltage, response, key):
            return .45, .98, np.zeros(13)

        trace = run_policy(self.scope, self.models, "gp_selective", 314,
                           budget=40, max_repeats=4, scorer=ambiguous)
        self.assertEqual(len(trace), 40)
        self.assertEqual(sum(r["attempt"] > 1 for r in trace), 4)
        self.assertTrue(all(not r["accepted"] for r in trace))
        self.assertTrue(all(r["decision"] == "inconclusive" for r in trace))
        self.assertTrue(all(r["strategy"] == "warmup" for r in trace[:12]))
        for previous, row in zip(trace, trace[1:]):
            if row["attempt"] == 2:
                self.assertEqual((row["row"], row["col"]), (previous["row"], previous["col"]))

    def test_good_repeat_can_recover_candidate_under_same_budget(self):
        def different(voltage, response, key):
            return (.40 if key[-1] == 1 else .08), .98, np.zeros(13)

        trace = run_policy(self.scope, self.models, "gp_selective", 314,
                           budget=24, max_repeats=2, scorer=different)
        self.assertEqual(len(trace), 24)
        self.assertEqual(sum(r["decision"] == "novelty" for r in trace), 2)
        self.assertTrue(all(r["attempt"] == 2 for r in trace if r["accepted"]))
        self.assertEqual(trace[-1]["remaining"], 0)

    def test_incremental_process_matches_direct_gp(self):
        positions = np.array([[0, 0], [.4, .2], [.8, .9], [.3, .2], [.7, .4]])
        gp = GaussianProcess(positions, 5)
        y = np.array([.15, .28, .91])
        for p, score in zip(positions[:3], y):
            gp.update(p, score)
        kernel = gp.variance * _matern(positions[:3], positions[:3]) + gp.noise * np.eye(3)
        cross = gp.variance * _matern(positions[:3], positions[3:])
        mean = gp.mean + cross.T @ np.linalg.solve(kernel, y - gp.mean)
        var = gp.variance - np.sum(cross * np.linalg.solve(kernel, cross), axis=0)
        np.testing.assert_allclose(gp.ucb(positions[3:]), mean + 1.5 * np.sqrt(var))

    def test_spent_rejections_stay_out_of_the_accepted_set_and_default_is_unchanged(self):
        def scorer(voltage, response, key):
            row, col, _ = key
            return (.95 if (row + col) % 3 == 0 else .05), .5 + .04 * col, np.zeros(13)

        default = run_policy(self.scope, self.models, "gp_qc", 314, budget=40, max_repeats=0, scorer=scorer)
        explicit = run_policy(self.scope, self.models, "gp_qc", 314, budget=40, max_repeats=0, scorer=scorer,
                              spend_rejected=False)
        spent = run_policy(self.scope, self.models, "gp_qc", 314, budget=40, max_repeats=0, scorer=scorer,
                           spend_rejected=True)
        self.assertEqual(default, explicit)
        self.assertNotEqual([(r["row"], r["col"]) for r in default], [(r["row"], r["col"]) for r in spent])
        for row in spent:
            rejected = (row["row"] + row["col"]) % 3 == 0
            self.assertEqual(row["decision"] == "artifact", rejected)
            self.assertEqual(row["accepted"], not rejected)
        self.assertEqual(len({(r["row"], r["col"]) for r in spent}), 40)

    def test_amplitude_free_quality_features_ignore_signal_scale(self):
        from micnovelty.improvement_features import observation_features

        scene = load_scene(PRESETS[0])
        y = scene.cube[5, 5]
        base = observation_features(scene.geometry, y)
        free = observation_features(scene.geometry, y, amplitude_free=True)
        scaled = observation_features(scene.geometry, 40. * y, amplitude_free=True)
        self.assertNotEqual(base[0], 0.)
        self.assertEqual(free[0], 0.)
        np.testing.assert_array_equal(base[1:], free[1:])
        np.testing.assert_allclose(scaled, free, rtol=1e-9, atol=1e-12)
        self.assertGreater(abs(observation_features(scene.geometry, 40. * y)[0] - base[0]), 3.)

    def test_a_corrupted_reading_never_clears_a_region(self):
        case = Case(PRESETS[0], "mixed", 314, 2, 1)
        records = [{"row": 0, "col": 0, "attempt": i, "decision": "novelty", "accepted": True}
                   for i in [1, 2]]
        result = annotate_and_score(case, "gp_selective", records, [(0, 0, 1, "clipping"),
                                     (0, 0, 2, "none")], np.array([[1]]))
        self.assertFalse(records[0]["new_discovery"])
        self.assertTrue(records[1]["new_discovery"])
        self.assertEqual(result["discovery_auc"], .5)
        self.assertEqual(result["accepted_artifacts"], 1)

    def test_revision_accounts_for_encounter_retention_and_second_reference(self):
        case = Case(PRESETS[0], "mixed", 4134, 3, 1)
        records = [
            {"call": i, "row": 0, "col": c, "attempt": a, "decision": d, "accepted": accept}
            for i, (c, a, d, accept) in enumerate(
                [(0, 1, "inconclusive", False), (0, 2, "novelty", True), (1, 1, "valid", True)], 1
            )
        ]
        result = annotate_and_score(case, "gp_diverse", records,
                                    [(0, 0, 1, "clipping"), (0, 0, 2, "none"), (0, 1, 1, "none")],
                                    np.array([[1, 2]]), np.array([[1, 0]]))
        self.assertEqual(result["regions_reached"], 2)
        self.assertEqual(result["regions_unmodified"], 2)
        self.assertEqual(result["regions_retained"], 2)
        self.assertEqual(result["regions_discovered"], 1)
        self.assertEqual(result["switch_regions_discovered"], 1)
        self.assertEqual(result["discovered_at_3"], 1)


if __name__ == "__main__":
    unittest.main()
