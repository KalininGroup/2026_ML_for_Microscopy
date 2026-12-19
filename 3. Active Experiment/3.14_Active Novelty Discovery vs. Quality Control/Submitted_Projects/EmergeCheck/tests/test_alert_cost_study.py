from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from micnovelty.agent import run_policy
from micnovelty.alert_cost_study import (
    RANDOM, RANDOM_TIES, RARITY, assert_reproduction, choose_threshold, expected_alerts, rescore,
    run_alert_cost_study, top_alerts,
)
from micnovelty.benchmark import Case


def reading(call, rarity, region=0, *, accepted=True, family="none"):
    return {"call": call, "row": 0, "col": call - 1, "attempt": 1, "rarity": rarity, "accepted": accepted,
            "decision": "valid" if accepted else "artifact", "artifact_family": family, "reference_region": region}


class AlertCostTests(unittest.TestCase):
    def setUp(self):
        self.calls = [
            reading(1, .95), reading(2, 1., 1), reading(3, 1.), reading(4, 1., 2, family="spikes"),
            reading(5, .60, 2), reading(6, .99, 1, accepted=False),
        ]
        self.regions = np.array([[0, 1, 0, 2, 2, 1]])
        self.case = Case("map", "mixed", 7, len(self.calls), 0)

    def test_threshold_changes_nominations_but_never_accepts_a_rejected_reading(self):
        strict = rescore(self.case, "gp_qc", self.calls, self.regions, .90)
        every = rescore(self.case, "gp_qc", self.calls, self.regions, 0.)
        self.assertEqual((strict["nominations"], strict["false_nominations"], strict["regions_discovered"]), (4, 3, 1))
        self.assertEqual((every["nominations"], every["false_nominations"], every["regions_discovered"]), (5, 3, 2))
        self.assertAlmostEqual(strict["discovery_auc"], np.mean([0, .5, .5, .5, .5, .5]))
        self.assertTrue(all(row["decision"] != "novelty" for row in self.calls))

    def test_reproduction_check_rejects_any_difference(self):
        scored = rescore(self.case, "gp_qc", self.calls, self.regions, .90)
        archived = {key: str(value) for key, value in scored.items()}
        assert_reproduction(archived, scored)
        with self.assertRaises(RuntimeError):
            assert_reproduction({**archived, "nominations": "5"}, scored)

    def test_expected_alerts_match_enumeration(self):
        certain, pool = [1], [0, 1, 2, 2, 0, 3]
        for draws in range(1, len(pool) + 1):
            lists = [certain + list(extra) for extra in combinations(pool, draws)]
            precision, regions = expected_alerts(certain, pool, draws)
            self.assertAlmostEqual(precision, np.mean([np.mean([hit > 0 for hit in hits]) for hits in lists]))
            self.assertAlmostEqual(regions, np.mean([len(set(hits) - {0}) for hits in lists]))

    def test_ties_follow_call_order_and_are_reported(self):
        rows = {row["selection"]: row for row in top_alerts(self.calls, 2)}
        self.assertEqual((rows[RARITY]["precision"], rows[RARITY]["regions_found"]), (.5, 1))
        self.assertTrue(rows[RARITY]["tie_at_cut"])
        self.assertEqual(rows[RARITY]["tied_readings"], 3)
        self.assertAlmostEqual(rows[RANDOM_TIES]["precision"], 1 / 3)
        self.assertAlmostEqual(rows[RANDOM]["precision"], 2 / 5)
        self.assertFalse(top_alerts(self.calls, 3)[0]["tie_at_cut"])

    def test_short_lists_hold_every_accepted_reading_and_equal_the_random_baseline(self):
        rows = {row["selection"]: row for row in top_alerts(self.calls, 10)}
        self.assertEqual((rows[RARITY]["alerts"], rows[RARITY]["short_list"]), (5, True))
        for selection in (RANDOM, RANDOM_TIES):
            self.assertAlmostEqual(rows[selection]["precision"], rows[RARITY]["precision"])
            self.assertAlmostEqual(rows[selection]["regions_found"], rows[RARITY]["regions_found"])

    def test_threshold_choice_ignores_the_held_out_map_and_prefers_fewer_alerts(self):
        sweep = [{"preset": preset, "threshold": threshold, "regions_discovered": found, "nominations": alerts}
                 for preset, threshold, found, alerts in (
                     ("a", 0., 2, 20), ("a", .5, 2, 10), ("a", .9, 1, 2),
                     ("b", 0., 2, 20), ("b", .5, 2, 10), ("b", .9, 1, 2),
                     ("c", 0., 90, 0), ("c", .5, 0, 0), ("c", .9, 0, 0))]
        self.assertEqual(choose_threshold(sweep, "c", 0.), .5)
        self.assertEqual(choose_threshold(sweep, "c", .2), .9)
        self.assertEqual(choose_threshold(sweep, "a", 0.), 0.)

    def test_only_the_included_policies_keep_their_path_under_another_threshold(self):
        scope = SimpleNamespace(scan_image=lambda channel: np.zeros((9, 9)),
                                spectroscopy=lambda x, y, units: (np.zeros(1), np.zeros(1)))
        models = SimpleNamespace(roughness_limit=1.)

        def scorer(voltage, response, key):
            row, col, _ = key
            return (.95 if (row + col) % 5 == 0 else .05), .6 + .05 * col, np.zeros(13)

        def path(policy, threshold, **options):
            with patch("micnovelty.agent.NOVELTY", threshold):
                trace = run_policy(scope, models, policy, 314, budget=40, max_repeats=0, scorer=scorer, **options)
            return [(row["row"], row["col"], row["accepted"], row["rarity"]) for row in trace]

        for policy, options in (("gp_naive", {}), ("gp_qc", {}), ("maximin", {}), ("gp_qc", {"spend_rejected": True})):
            with self.subTest(policy=policy, **options):
                self.assertEqual(path(policy, 0., **options), path(policy, .9, **options))
        self.assertNotEqual(path("gp_diverse", 0.), path("gp_diverse", .9))

    def test_threshold_repeats_do_not_read_the_nomination(self):
        scope = SimpleNamespace(scan_image=lambda channel: np.zeros((9, 9)),
                                spectroscopy=lambda x, y, units: (np.zeros(1), np.zeros(1)))
        models = SimpleNamespace(roughness_limit=1., repeat_prior=.1, repeat_probability=lambda q, rarity: .3)

        def scorer(voltage, response, key):
            row, col, _ = key
            return (.45 if (row + col) % 3 == 0 else .05), .6 + .05 * col, np.zeros(13)

        def path(policy, threshold):
            with patch("micnovelty.agent.NOVELTY", threshold):
                trace = run_policy(scope, models, policy, 314, budget=40, max_repeats=4, scorer=scorer)
            return [(row["row"], row["col"], row["attempt"]) for row in trace]

        self.assertEqual(path("gp_threshold_repeat", 0.), path("gp_threshold_repeat", .9))
        self.assertEqual(sum(attempt == 2 for *_, attempt in path("gp_threshold_repeat", .9)), 4)
        self.assertNotEqual(path("gp_selective", 0.), path("gp_selective", .9))

    def test_existing_results_are_preserved(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / "results.md").write_text("kept", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_alert_cost_study(folder)


if __name__ == "__main__":
    unittest.main()
