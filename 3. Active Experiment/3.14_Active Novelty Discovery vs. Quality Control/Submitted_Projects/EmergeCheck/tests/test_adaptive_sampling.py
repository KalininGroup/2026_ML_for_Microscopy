"""Evidence, budget and split invariants for adaptive acquisition."""

from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
from scipy import ndimage

from micnovelty.adaptive_sampling import PROBE, RefinementPlan, RefinementSampling
from micnovelty.adaptive_study import ADAPTIVE, select


class RefinementTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.zeros((10, 10), dtype=int)
        self.image = np.zeros((10, 10))
        self.signal = np.linspace(-1., 1., 32)
        self.visited = np.zeros(100, dtype=bool)
        self.gp = SimpleNamespace(n=0, variance=.30**2)
        self.covariates = np.zeros((100, 2))

    def acquire(self, sampler, pixel, call, response, *, accepted=True, probe=None):
        self.visited[pixel] = True
        status = "novelty" if accepted else "inconclusive"
        row = {"call": call, "accepted": accepted, "remaining": 200 - call, "strategy": "group_gp"}
        row.update(sampler.record(pixel, call, status, .97, response, self.visited, row["remaining"], check=probe))
        sampler.refine(row, pixel, response, self.visited, probe, self.gp, self.covariates)
        return row

    def test_two_curves_do_not_split_and_third_preserves_the_measured_history(self):
        plan = RefinementPlan(mode="local", groups=1)
        sampler = RefinementSampling(self.labels, self.image, plan)
        self.assertFalse(self.acquire(sampler, 22, 13, self.signal)["partition_changed"])
        self.assertFalse(self.acquire(sampler, 77, 14, -self.signal)["partition_changed"])
        row = self.acquire(sampler, 23, 15, self.signal)
        self.assertTrue(row["partition_changed"])
        self.assertEqual(row["refinement_event"], "passive_confirmed")
        self.assertEqual(row["refinement_anchor_calls"], "13,14")
        self.assertEqual(sampler.counts.sum(), 3)
        for region in np.unique(sampler.labels):
            self.assertEqual(ndimage.label(sampler.labels.reshape((10, 10)) == region)[1], 1)

    def test_qc_rejection_does_not_create_an_anchor(self):
        plan = RefinementPlan(mode="local", groups=1, probe_limit=2)
        sampler = RefinementSampling(self.labels, self.image, plan)
        self.acquire(sampler, 22, 13, self.signal, accepted=False)
        self.acquire(sampler, 77, 14, -self.signal)
        self.assertFalse(sampler.pending)
        self.assertEqual([item.call for item in sampler.anchors[0]], [14])

    def test_probe_is_a_new_pixel_and_failed_qc_preserves_partition(self):
        plan = RefinementPlan(mode="local", groups=1, probe_limit=2)
        sampler = RefinementSampling(self.labels, self.image, plan)
        self.acquire(sampler, 22, 13, self.signal)
        second = self.acquire(sampler, 77, 14, -self.signal)
        self.assertEqual(second["refinement_event"], "probe_queued")
        self.gp.posterior = lambda data: (np.zeros(len(data)), np.zeros(len(data)))
        point, probe = sampler.take(self.visited, self.gp, self.covariates)
        self.assertFalse(self.visited[point])
        self.assertEqual(probe.kind, PROBE)
        row = self.acquire(sampler, point, 15, self.signal, accepted=False, probe=probe)
        self.assertEqual(row["source_call"], 13)
        self.assertEqual(row["second_source_call"], 14)
        self.assertEqual(row["refinement_event"], "probe_failed_qc")
        self.assertFalse(row["partition_changed"])
        self.assertEqual(sum(sampler.counts), 3)

    def test_posterior_uses_prior_mean_where_gp_is_fully_uncertain(self):
        plan = RefinementPlan(mode="posterior", groups=2, weight=.75)
        sampler = RefinementSampling(self.labels, self.image, plan)
        self.gp.n = 20
        self.gp.posterior = lambda data: (np.ones(len(data)), np.r_[np.zeros(50), np.full(50, .3)])
        replacement = (np.indices((10, 10))[0] >= 5).astype(int)
        with patch("micnovelty.adaptive_sampling._slic_channels", return_value=replacement) as mocked:
            self.acquire(sampler, 1, 39, self.signal)
            mocked.assert_not_called()
            row = self.acquire(sampler, 55, 40, self.signal)
            self.assertTrue(row["partition_changed"])
            features = mocked.call_args.args[0]
            np.testing.assert_allclose(features[:5, :, 1], .75)
            np.testing.assert_allclose(features[5:, :, 1], .375)
            np.testing.assert_array_equal(sampler.counts, [1, 1])

    def test_development_selection_rejects_quality_regression(self):
        records = []
        for scenario in ("mixed", "replay"):
            for arm in ("gp_qc", *ADAPTIVE):
                records.append({"outer_preset": "held out", "scenario": scenario, "policy": arm,
                                "discovery_auc": .5 if arm == "posterior_heavy" else .3,
                                "accepted_artifacts": 2 if arm == "posterior_heavy" else 0.5})
        choice = select(records)["held out"]
        self.assertNotEqual(choice["chosen"], "posterior_heavy")
        self.assertTrue(choice["eligible"])

    def test_neutral_spectral_layer_preserves_topography_only_slico(self):
        image = np.random.default_rng(43).normal(size=(32, 32))
        image[0, 0] = 20.
        sampler = RefinementPlan(groups=16).start(image, 0)
        initial = sampler.labels.copy()
        gp = SimpleNamespace(variance=.30**2, posterior=lambda x: (np.ones(len(x)), np.full(len(x), .30)))
        self.assertFalse(sampler._posterior_partition(gp, np.zeros((image.size, 2))))
        np.testing.assert_array_equal(sampler.labels, initial)
