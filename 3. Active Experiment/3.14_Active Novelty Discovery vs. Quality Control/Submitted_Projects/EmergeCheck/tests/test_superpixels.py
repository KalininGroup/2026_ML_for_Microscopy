"""Allocation, action pairing and budget invariants for grouped acquisition."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.ndimage import label

from micnovelty.agent import run_policy
from micnovelty.group_sampling import (
    FollowUp, GroupPlan, NEIGHBOR, REPLICATE, compare_readings, partition,
)


class PublicScope:
    def __init__(self):
        r, c = np.indices((16, 16))
        self.image = np.sin(r / 4) + np.cos(c / 3)
        self.actual_calls = []

    def scan_image(self, channel):
        if channel != "image":
            raise AssertionError("Only the public topography is allowed")
        return self.image

    def spectroscopy(self, x, y, units):
        if units != "px":
            raise AssertionError("Coordinates must be pixel indices")
        self.actual_calls.append((y, x))
        return np.linspace(-1, 1, 12), np.linspace(-2, 2, 12)


class SuperpixelTests(unittest.TestCase):
    def test_partition_is_deterministic_exhaustive_and_connected(self):
        scope = PublicScope()
        for method in ("blocks", "slico"):
            with self.subTest(method=method):
                a = partition(scope.image, method, 16)
                np.testing.assert_array_equal(a, partition(scope.image, method, 16))
                self.assertEqual(a.shape, scope.image.shape)
                self.assertGreater(a.max(), 0)
                for region in np.unique(a):
                    self.assertEqual(label(a == region)[1], 1)

    def test_gp_and_group_counts_both_influence_the_selected_pixel(self):
        sampler = GroupPlan(kind="blocks", groups=4).start(np.zeros((4, 4)), max_repeats=0)
        choices = np.array([0, 1, 2])
        ucb = np.array([.7, .9, .8])
        rng = np.random.default_rng(42)
        self.assertEqual(sampler.choose(choices, ucb, rng), 1)
        sampler.counts[sampler.labels[1]] = 3
        self.assertEqual(sampler.choose(choices, ucb, rng), 2)

    def test_neighbor_and_repeat_are_different_charged_actions(self):
        scope = PublicScope()
        model = SimpleNamespace(roughness_limit=1.0, repeat_prior=.1)
        plan = GroupPlan(groups=16, neighbor_limit=3, repeat_limit=2)
        trace = run_policy(scope, model, "gp_qc", 7314, budget=32, max_repeats=2, group_plan=plan,
                           scorer=lambda v, s, key: (.05, .99, np.zeros(13)))
        self.assertEqual(len(trace), len(scope.actual_calls))
        self.assertEqual(len(trace), 32)
        self.assertEqual(trace[-1]["remaining"], 0)
        self.assertTrue(all(row["strategy"] == "warmup" for row in trace[:12]))
        for kind, cap in ((NEIGHBOR, 3), (REPLICATE, 2)):
            matches = [row for row in trace if row["strategy"] == kind]
            self.assertEqual(len(matches), cap)
            self.assertEqual(len({r["group"] for r in matches}), cap)
            for row in matches:
                source = trace[row["source_call"] - 1]
                self.assertLess(source["call"], row["call"])
                self.assertEqual(source["group"], row["group"])
                self.assertEqual(row["followup_outcome"], "corroborated")
                if kind == NEIGHBOR:
                    self.assertNotEqual((source["row"], source["col"]), (row["row"], row["col"]))
                    self.assertEqual(row["attempt"], 1)
                else:
                    self.assertEqual((source["row"], source["col"]), (row["row"], row["col"]))
                    self.assertEqual(row["attempt"], 2)

    def test_artifact_or_disagreement_does_not_corroborate_a_novelty(self):
        baseline = np.linspace(-2, 2, 12)
        repeat = FollowUp(REPLICATE, 2, 1, "novelty", baseline)
        unknown = FollowUp(REPLICATE, 2, 1, "inconclusive", baseline)
        self.assertEqual(compare_readings(repeat, "artifact", baseline)[0], "inconclusive")
        self.assertEqual(compare_readings(repeat, "novelty", -baseline)[0], "different")
        self.assertEqual(compare_readings(unknown, "novelty", baseline)[0], "recovered_candidate")

    def test_no_neighbor_is_scheduled_from_inconclusive_or_exhausted_region(self):
        sampler = GroupPlan(kind="blocks", groups=4, neighbor_limit=2, repeat_limit=2).start(
            np.zeros((4, 4)), max_repeats=2
        )
        visited = sampler.labels == 0
        sampler.record(0, 13, "novelty", .99, np.zeros(5), visited, 1)
        self.assertEqual([check.kind for check in sampler.pending], [REPLICATE])
        sampler.pending.clear()
        sampler.record(8, 14, "inconclusive", .99, np.zeros(5), visited, 1)
        self.assertEqual([check.kind for check in sampler.pending], [REPLICATE])

    def test_budget_with_no_followup_slots_preserves_warmup(self):
        scope = PublicScope()
        model = SimpleNamespace(roughness_limit=1.0, repeat_prior=.1)
        plan = GroupPlan(kind="blocks", groups=4, neighbor_limit=4, repeat_limit=4)
        trace = run_policy(scope, model, "gp_qc", 7314, budget=13, group_plan=plan,
                           scorer=lambda v, s, key: (.05, .99, np.zeros(13)))
        self.assertEqual(len(trace), 13)
        self.assertTrue(all(row["source_call"] is None for row in trace))

    def test_coverage_only_keeps_regular_gp_and_replaces_only_coverage_turns(self):
        scope = PublicScope()
        model = SimpleNamespace(roughness_limit=1.0, repeat_prior=.1)
        plan = GroupPlan(kind="blocks", groups=16, coverage_only=True)
        trace = run_policy(scope, model, "gp_qc", 7314, budget=24, group_plan=plan,
                           scorer=lambda v, s, key: (.05, .99, np.zeros(13)))
        coverage = [r["call"] for r in trace if r["strategy"] == "group_coverage"]
        self.assertEqual(coverage, [16, 20, 24])
        counts = np.bincount([row["group"] for row in trace[:15]], minlength=16)
        self.assertEqual(counts[trace[15]["group"]], counts.min())
        self.assertEqual(sum(r["strategy"] == "group_gp" for r in trace), 9)
