"""Synthetic signals isolate decisions at the cap and tolerance boundaries."""

import math
from unittest import TestCase

from sem319.dataset import LONG, QUICK, SE
from sem319.policy import decide

PRICES = {QUICK: 0.3, SE: 0.3, LONG: 10.0}


def reading(value=0.25, **changes):
    return dict(
        {
            "local": value,
            "soft": value,
            "hard": value,
            "degenerate": False,
            "span_pp": 2.0,
        },
        **changes,
    )


class TestPolicy(TestCase):
    def measure(
        self,
        *,
        v2=0.27,
        revision=1.0,
        flat=False,
        se=0.25,
        long=None,
        threshold=0.27,
        original=None,
        fixed=None,
        filtered=None,
        budget=10.5,
        expected=(QUICK,),
    ):
        requests = []
        calls = []

        def acquire(view):
            requests.append(view)
            self.assertEqual(requests, list(expected[: len(requests)]))

            def get(name):
                calls.append((view, name))
                if view == SE:
                    self.assertEqual(name, "soft")
                    return se
                if view == LONG:
                    self.assertEqual(name, "fixed")
                    return long
                if name == "small":
                    return {
                        "estimate": v2,
                        "revision": revision,
                        "uniform": flat,
                        "mask": "small_threshold",
                        "threshold": threshold,
                    }
                if name == "original":
                    return original or reading()
                if name == "fixed":
                    return fixed or reading()
                self.assertIn(name, ("g1q", "g1h", "g2q", "g2h"))
                return filtered

            return get

        d = decide(acquire, PRICES, budget)
        self.assertEqual(requests, list(expected))
        self.assertEqual(len(calls), len(set(calls)))
        return d.result

    def test_both_models_change_the_answer_without_another_view(self):
        self.assertAlmostEqual(self.measure().estimate, 0.26)
        self.assertAlmostEqual(self.measure(v2=0.29).estimate, 0.27)
        self.assertAlmostEqual(self.measure(original=reading(0.23)).estimate, 0.25)
        self.assertEqual(self.measure().count, 2)

    def test_exact_tolerance_and_budget(self):
        a = self.measure(v2=0.30, revision=5.0, budget=0.30)
        self.assertTrue(a.report)
        b = self.measure(revision=6.0, se=0.32, budget=0.6, expected=(QUICK, SE))
        self.assertTrue(b.report)
        self.assertFalse(self.measure(revision=6.0, budget=0.59).report)

    def test_confirmation_does_not_replace_the_bse_value_or_retry(self):
        for se, ok in [(0.28, True), (0.9, False)]:
            a = self.measure(v2=0.27, revision=7, se=se, expected=(QUICK, SE))
            self.assertEqual(a.report, ok)
            self.assertEqual(a.estimate, 0.27)
        self.assertFalse(self.measure(revision=7, budget=0.3).report)

    def test_conflict_cannot_use_se_as_a_second_vote(self):
        for se in (0.24, 0.81):
            a = self.measure(v2=0.81, original=reading(hard=0.23, soft=0.27), se=se)
            self.assertTrue(a.report)
            self.assertAlmostEqual(a.estimate, 0.27)
            self.assertEqual(a.score_type, "BSE_support")
        # A wide initial envelope or an unstable quadrant split still requires review.
        self.assertFalse(
            self.measure(v2=0.6, original=reading(hard=0.21, soft=0.29)).report
        )
        self.assertFalse(self.measure(v2=0.6, original=reading(span_pp=11.0)).report)
        b = self.measure(v2=0.6, original=reading(0.42))
        self.assertFalse(b.report)
        self.assertAlmostEqual(b.estimate, 0.425)

    def test_failed_repeat_can_only_release_supported_fixed_counts(self):
        failing = {
            "original": reading(soft=0.9),
            "fixed": reading(soft=0.9),
            "filtered": reading(span_pp=11.0),
        }
        for threshold, passed in [(0.01, True), (0.06, True), (0.061, False)]:
            r = self.measure(
                **failing,
                v2=0.08,
                threshold=threshold,
                long=reading(0.55, hard=0.01),
                expected=(QUICK, LONG),
            )
            self.assertEqual(r.report, passed)
            self.assertAlmostEqual(
                r.estimate, (0.01 + threshold) / 2 if passed else 0.08
            )
            self.assertEqual(r.mask, "mean_long_fixed")
        self.assertFalse(
            self.measure(
                **failing,
                threshold=0.01,
                long=reading(0.55, hard=0.01, degenerate=True),
                expected=(QUICK, LONG),
            ).report
        )
        self.assertEqual(self.measure(**failing, v2=0.08, budget=0.5).estimate, 0.08)

    def test_reprocessing_reuses_quick_image(self):
        bad = reading(hard=0.9, soft=0.8)
        a = self.measure(original=bad, fixed=bad, filtered=reading(0.27))
        self.assertTrue(a.report)
        self.assertIn("g1", a.steps)
        self.assertNotIn("g2", a.steps)
        self.assertEqual(a.count, 3)

    def test_failed_ladder_long_guard_and_budget(self):
        failed = {
            "original": reading(soft=0.9),
            "fixed": reading(soft=0.9),
            "filtered": reading(span_pp=11.0),
        }
        for long, ok in [
            (reading(0.4), True),
            (reading(0.4, hard=0.7), False),
            (reading(0.4, span_pp=11.0), False),
            (reading(0.4, degenerate=True), False),
        ]:
            a = self.measure(**failed, long=long, budget=10.3, expected=(QUICK, LONG))
            self.assertEqual((a.report, a.estimate), (ok, 0.4))
            self.assertEqual(a.count, 5)
        self.assertFalse(self.measure(**failed, budget=10.29).report)

    def test_flat_occupancy_cannot_confirm(self):
        self.assertFalse(self.measure(flat=True, budget=1.0).report)
        a = self.measure(flat=True, long=reading(0.45), expected=(QUICK, LONG))
        self.assertEqual(a.estimate, 0.45)

    def test_invalid_budget_or_price_precedes_acquisition(self):
        for cap in [0.2, math.nan, math.inf]:
            with self.assertRaises(ValueError):
                decide(self.fail, PRICES, cap)
        for price in [0, -1, math.nan]:
            with self.assertRaises(ValueError):
                decide(self.fail, {**PRICES, SE: price})
