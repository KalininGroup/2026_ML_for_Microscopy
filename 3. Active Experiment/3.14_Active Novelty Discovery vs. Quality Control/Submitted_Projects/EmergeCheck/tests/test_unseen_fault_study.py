import tempfile
import unittest
from itertools import groupby, islice
from pathlib import Path

import mexpsimu
import numpy as np

from micnovelty.agent import ObservationScorer
from micnovelty.benchmark import Case, run_paired_cases
from micnovelty.improvement_study import _initialize, _online
from micnovelty.models import train_models
from micnovelty.simulator import (
    BURST_CALLS, ControlledMicroscope, FAMILIES, FAMILY_SCENARIOS, PREVALENCE, PRESETS, burst_timeline, load_scene,
)
from micnovelty.unseen_fault_study import ARMS, NEW_SEEDS, _blind_arm, _recorded_seeds, run_unseen_fault_study


class FaultScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = mexpsimu.Microscope(PRESETS[0])

    def faults(self, scenario, seed=7, positions=range(400)):
        truth = []
        scope = ControlledMicroscope(PRESETS[0], scenario, seed, truth, base_scope=self.base)
        readings = [scope.spectroscopy(p % 65, p // 65, "px")[1] for p in positions]
        return readings, [family for *_, family in truth]

    def test_single_family_scenarios_inject_only_that_family(self):
        for scenario, family in FAMILY_SCENARIOS.items():
            with self.subTest(scenario=scenario):
                _, faults = self.faults(scenario)
                self.assertEqual(set(faults), {"none", family})
                self.assertAlmostEqual(np.mean([f != "none" for f in faults]), PREVALENCE, delta=.05)

    def test_burst_chain_has_the_declared_prevalence_and_length(self):
        timeline = list(islice(burst_timeline(7, "chain"), 200_000))
        bursts = [(family, len(list(run))) for family, run in groupby(timeline) if family != "none"]
        self.assertAlmostEqual(np.mean([f != "none" for f in timeline]), PREVALENCE, delta=.01)
        self.assertAlmostEqual(np.mean([length for _, length in bursts]), BURST_CALLS, delta=.6)
        self.assertEqual({family for family, _ in bursts}, set(FAMILIES))
        first = [next(burst_timeline(seed, "chain")) != "none" for seed in range(4000)]
        self.assertAlmostEqual(np.mean(first), PREVALENCE, delta=.02)

    def test_burst_follows_the_call_index_whatever_the_position(self):
        _, forward = self.faults("burst")
        _, backward = self.faults("burst", positions=range(399, -1, -1))
        self.assertEqual(forward, backward)
        self.assertEqual(forward, list(islice(burst_timeline(7, PRESETS[0]), 400)))


class BlindGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenes = {name: load_scene(name) for name in PRESETS}
        development = [cls.scenes[name] for name in PRESETS[1:]]
        cls.seen = train_models(development, True, "opening")
        cls.blind = train_models(development, True, "opening",
                                 fault_families=tuple(f for f in FAMILIES if f != "clipping"))

    def test_blind_gate_changes_quality_and_nothing_else(self):
        scene = self.scenes[PRESETS[0]]
        features = np.stack([self.seen.features(scene.geometry, scene.cube[r, r]) for r in range(60)])
        (q_seen, rarity_seen), (q_blind, rarity_blind) = (m.predict_many(features) for m in (self.seen, self.blind))
        self.assertEqual(self.seen.report["training_families"], FAMILIES)
        self.assertNotIn("clipping", self.blind.report["training_families"])
        self.assertFalse(np.array_equal(q_seen, q_blind))
        np.testing.assert_array_equal(rarity_seen, rarity_blind)
        np.testing.assert_array_equal(self.seen.novelty.reference, self.blind.novelty.reference)

    def test_burst_readings_need_one_scorer_per_arm(self):
        preset, seed = PRESETS[0], 7
        faults = list(islice(burst_timeline(seed, preset), 200))
        faulty, clean = next(i for i, f in enumerate(faults) if f != "none"), faults.index("none")
        base = mexpsimu.Microscope(preset)

        def visit(call):
            """The same site read for the first time at a chosen call."""
            scope = ControlledMicroscope(preset, "burst", seed, [], base_scope=base)
            for other in range(call):
                scope.spectroscopy(other % 65, other // 65, "px")
            return scope.spectroscopy(30, 30, "px")

        key = 30, 30, 1
        shared = ObservationScorer(self.seen)
        first = shared(*visit(clean), key)
        self.assertIs(shared(*visit(faulty), key), first)
        self.assertNotEqual(ObservationScorer(self.seen)(*visit(faulty), key)[0], first[0])

    def test_burst_arms_are_independent_and_share_the_fault_timeline(self):
        scene = self.scenes[PRESETS[0]]
        arms = (*ARMS, _blind_arm("clipping"))
        models = {PRESETS[0]: {ARMS[0].model_key: self.seen, arms[2].model_key: self.blind}}
        references = {PRESETS[0]: (scene.regions, scene.geometry.switching_reference(scene.cube)[0])}

        def episodes(order):
            rows = run_paired_cases([Case(PRESETS[0], "burst", 7, 200, 0)], 1, _initialize,
                                    (models, references, order, None, False), _online, lambda *a, **k: None)
            return {row["policy"]: row for row in rows}

        together = episodes(arms)
        self.assertEqual(together, episodes(arms[::-1]))
        for arm in arms:
            self.assertEqual(together[arm.name], episodes((arm,))[arm.name])
        faulty = sum(f != "none" for f in islice(burst_timeline(7, PRESETS[0]), 200))
        self.assertGreater(faulty, 0)
        self.assertEqual({row["artifact_calls"] for row in together.values()}, {faulty})


class ProtocolTests(unittest.TestCase):
    def test_new_seeds_are_unused_and_previous_results_are_never_overwritten(self):
        known = _recorded_seeds("unseen-faults")
        self.assertFalse(set(NEW_SEEDS) & known)
        self.assertTrue({4134, 14401, 27001, 52001} <= known)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "kept.txt").write_text("previous result", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_unseen_fault_study(folder)


if __name__ == "__main__":
    unittest.main()
