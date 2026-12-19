"""Unit and integration tests for A2 weighted multi-template inference."""
import json
import math
from pathlib import Path
import unittest

import cascade_hunters as ch
from cascade_hunters.baseline import Baseline
import numpy as np

from evaluation.protocol import BASE, FULL, validate
from src.synthetic import training

try:
    from inference import (
        GridSpec,
        action_rms_sigmas,
        fit_temperature,
        full_posterior,
        infer_from_scores,
        near_hit_confidence,
        nominal_near_mask,
        prior_masses,
        score_transform,
        top_k_indices,
        topk_weights,
    )
    from method import build
except ImportError:
    from approaches.a2.inference import (
        GridSpec,
        action_rms_sigmas,
        fit_temperature,
        full_posterior,
        infer_from_scores,
        near_hit_confidence,
        nominal_near_mask,
        prior_masses,
        score_transform,
        top_k_indices,
        topk_weights,
    )
    from approaches.a2.method import build


def _toy_grid():
    rows = [
        {"name": "a0", "theta": 1.00, "eps": 4.0, "w0w1": 0.8},
        {"name": "a1", "theta": 1.02, "eps": 5.0, "w0w1": 0.8},
        {"name": "a2", "theta": 1.04, "eps": 6.0, "w0w1": 0.8},
        {"name": "a3", "theta": 1.06, "eps": 6.0, "w0w1": 0.8},
        {"name": "a4", "theta": 1.10, "eps": 10.0, "w0w1": 0.8},
        {"name": "b0", "theta": 1.00, "eps": 4.0, "w0w1": 0.7},
        {"name": "b1", "theta": 1.02, "eps": 4.0, "w0w1": 0.7},
        {"name": "b2", "theta": 1.02, "eps": 6.0, "w0w1": 0.7},
        {"name": "c0", "theta": 1.04, "eps": 6.0, "w0w1": 0.9},
        {"name": "c1", "theta": 1.06, "eps": 6.0, "w0w1": 0.9},
    ]
    return GridSpec.from_index(rows)


class A2InferenceTests(unittest.TestCase):
    def test_nominal_threshold_edges_physical_units(self):
        grid = _toy_grid()
        # 1.06 - 1.04 = 0.020000000000000018 in IEEE 754; must be neighbors in exact units.
        self.assertEqual(grid.H_grid[2, 3], 1.0)
        self.assertEqual(grid.H_grid[3, 2], 1.0)
        mask_104 = nominal_near_mask(1.04, 6.0, 0.8, grid)
        self.assertTrue(mask_104[3])
        # Never exploit scorer numerical slack (0.021 or 1.0001).
        mask_slack_t = nominal_near_mask(1.0205, 4.0, 0.8, grid)
        self.assertFalse(mask_slack_t[0])
        mask_slack_e = nominal_near_mask(1.00, 5.00005, 0.8, grid)
        self.assertFalse(mask_slack_e[0])
        # Different w0w1 never neighbors even with identical (theta, eps).
        self.assertEqual(grid.H_grid[0, 5], 0.0)
        self.assertEqual(grid.H_grid[2, 8], 0.0)
        # Check real 86-template grid neighborhood sizes.
        real_grid = GridSpec.from_index(ch.theory_index())
        self.assertEqual(len(real_grid.names), 86)
        # Verify H_grid agrees 100% with nominal_near_mask on all 86 points.
        for j in range(86):
            mask = nominal_near_mask(real_grid.thetas[j], real_grid.epss[j],
                                     real_grid.w0w1s[j], real_grid)
            np.testing.assert_array_equal(real_grid.H_grid[j], mask.astype(np.float64))
        sizes_07 = set(real_grid.H_grid.sum(axis=1)[real_grid.w0w1s == 0.7].astype(int))
        sizes_08 = set(real_grid.H_grid.sum(axis=1)[real_grid.w0w1s == 0.8].astype(int))
        sizes_09 = set(real_grid.H_grid.sum(axis=1)[real_grid.w0w1s == 0.9].astype(int))
        self.assertEqual(sizes_07, {2, 3})
        self.assertEqual(sizes_08, {4, 6, 9})
        self.assertEqual(sizes_09, {2, 3})

    def test_top1_parity_and_tie_hierarchy(self):
        grid = _toy_grid()
        # Exact tie at indices 2 and 3: starter index 2 must win K=1.
        r = np.array([0.1, 0.2, 0.9, 0.9, 0.0, 0.1, 0.1, 0.1, 0.1, 0.1])
        self.assertEqual(top_k_indices(r, 1), [2])
        for decision in ("window", "vote"):
            for weighting in ("uniform", "proportional", "exp"):
                out = infer_from_scores(r, grid, decision=decision, weighting=weighting,
                                        k=1, beta=10.0)
                self.assertEqual((out["theta"], out["eps"], out["w0w1"]), (1.04, 6.0, 0.8))

        # Tie-breaking in window: utility tie -> greater individual mass wins.
        # Put mass on a0=(1.00,4) and a1=(1.02,5): both cover each other so U(a0)=U(a1)=1.
        # a1 has higher r -> higher mass -> a1 wins.
        r_mass = np.array([0.80, 0.85, 0.10, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        out = infer_from_scores(r_mass, grid, decision="window", weighting="exp", k=2, beta=5.0)
        self.assertEqual((out["theta"], out["eps"], out["w0w1"]), (1.02, 5.0, 0.8))

        # Utility + mass tie -> higher original correlation wins.
        # Uniform K=2 on a0 (0.80) and a1 (0.85): U(a0)=U(a1)=1, q(a0)=q(a1)=0.5 -> a1 wins by r.
        out_u = infer_from_scores(r_mass, grid, decision="window", weighting="uniform", k=2)
        self.assertEqual((out_u["theta"], out_u["eps"], out_u["w0w1"]), (1.02, 5.0, 0.8))

        # Utility + mass + r tie -> lowest starter index wins.
        r_tie = np.array([0.85, 0.85, 0.10, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        out_t = infer_from_scores(r_tie, grid, decision="window", weighting="uniform", k=2)
        self.assertEqual((out_t["theta"], out_t["eps"], out_t["w0w1"]), (1.00, 4.0, 0.8))

    def test_finite_weights_and_numerical_stability(self):
        # Extreme correlation values including exact 1.0 and -1.0.
        r = np.array([1.0, 0.999999, 0.5, 0.0, -0.5, -1.0])
        s = score_transform(r, "profile")
        self.assertTrue(np.all(np.isfinite(s)))
        self.assertTrue(np.all(s >= 0.0))
        self.assertAlmostEqual(s[3], 0.0, places=15)
        self.assertAlmostEqual(s[4], 0.0, places=15)
        self.assertAlmostEqual(s[5], 0.0, places=15)
        self.assertAlmostEqual(s[2], -0.5 * math.log(0.75), places=15)
        expected_high = -0.5 * math.log((1.0 - 0.999999) * (1.0 + 0.999999))
        self.assertAlmostEqual(s[1], expected_high, places=12)
        self.assertGreater(s[0], s[1])

        # Huge beta stays finite and normalized.
        q = full_posterior(r, beta=5000.0, family="linear")
        self.assertTrue(np.all(np.isfinite(q)))
        self.assertAlmostEqual(float(q.sum()), 1.0, places=12)
        qp = full_posterior(r, beta=5000.0, family="profile")
        self.assertTrue(np.all(np.isfinite(qp)))
        self.assertAlmostEqual(float(qp.sum()), 1.0, places=12)

        # Proportional fallback when all top-K correlations <= 0.
        r_neg = np.array([-0.1, -0.2, -0.3, -0.4, -0.5, -0.6])
        idx_k, q_k = topk_weights(r_neg, k=5, weighting="proportional")
        self.assertEqual(idx_k, [0, 1, 2, 3, 4])
        np.testing.assert_allclose(q_k[:5], np.full(5, 0.2), atol=1e-15)
        self.assertEqual(q_k[5], 0.0)

    def test_truncation_behavior(self):
        grid = _toy_grid()
        r = np.array([0.80, 0.78, 0.77, 0.76, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50])
        q_full = full_posterior(r, beta=20.0, family="linear")
        idx3, q3 = topk_weights(r, k=3, weighting="exp", beta=20.0, family="linear")
        self.assertEqual(idx3, [0, 1, 2])
        self.assertAlmostEqual(float(q3.sum()), 1.0, places=12)
        self.assertTrue(np.all(q3[3:] == 0.0))
        np.testing.assert_allclose(q3[idx3], q_full[idx3] / q_full[idx3].sum(), atol=1e-12)

        # Equal-ratio prior check on toy grid (5 of 0.8, 3 of 0.7, 2 of 0.9).
        pi_eq = prior_masses(grid.w0w1s, "equal_ratio")
        for w in (0.7, 0.8, 0.9):
            self.assertAlmostEqual(float(pi_eq[grid.w0w1s == w].sum()), 1.0 / 3.0, places=12)

    def test_ratio_handling_and_ties(self):
        grid = _toy_grid()
        # Top-5: b0 (0.7, rank 0), a0 (0.8, rank 1), a1 (0.8, rank 2), b1 (0.7, rank 3), c0 (0.9, rank 4)
        # Uniform5 gives mass 0.4 to 0.7 (best rank 0), 0.4 to 0.8 (best rank 1), 0.2 to 0.9.
        # Ratio tie between 0.7 and 0.8 must resolve to 0.7 (highest-ranked member).
        r = np.array([0.88, 0.87, 0.10, 0.10, 0.10, 0.90, 0.86, 0.10, 0.85, 0.10])
        out = infer_from_scores(r, grid, decision="vote", weighting="uniform", k=5)
        self.assertEqual(out["w0w1"], 0.7)
        # Conditional mean over b0=(1.00, 4) and b1=(1.02, 4) -> (1.01, 4.0)
        self.assertAlmostEqual(out["theta"], 1.01, places=12)
        self.assertAlmostEqual(out["eps"], 4.0, places=12)

        # Under proportional5, b0+b1 = 0.90+0.86 = 1.76 > a0+a1 = 0.88+0.87 = 1.75 -> 0.7 wins.
        out_p = infer_from_scores(r, grid, decision="vote", weighting="proportional", k=5)
        self.assertEqual(out_p["w0w1"], 0.7)
        expected_theta = (0.90 * 1.00 + 0.86 * 1.02) / (0.90 + 0.86)
        self.assertAlmostEqual(out_p["theta"], expected_theta, places=12)

    def test_separated_modes_and_midpoint_covering(self):
        grid = _toy_grid()
        # Case A: Widely separated modes a0=(1.00, 4, 0.8) and a4=(1.10, 10, 0.8).
        r_sep = np.array([0.90, 0.10, 0.10, 0.10, 0.89, 0.0, 0.0, 0.0, 0.0, 0.0])
        out_vote = infer_from_scores(r_sep, grid, decision="vote", weighting="uniform", k=2)
        out_win = infer_from_scores(r_sep, grid, decision="window", weighting="exp", k=2, beta=10.0)
        # Vote lands in empty middle (1.05, 7.0); window stays on higher-mass mode a0=(1.00, 4.0).
        self.assertAlmostEqual(out_vote["theta"], 1.05, places=12)
        self.assertAlmostEqual(out_vote["eps"], 7.0, places=12)
        self.assertEqual((out_win["theta"], out_win["eps"], out_win["w0w1"]), (1.00, 4.0, 0.8))

        # Case B: Bridgeable pair a0=(1.00, 4, 0.8) and a2=(1.04, 6, 0.8):
        # Neither covers the other, but a1=(1.02, 5, 0.8) covers BOTH!
        r_bridge = np.array([0.90, 0.50, 0.88, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        out_b = infer_from_scores(r_bridge, grid, decision="window", weighting="exp", k=2, beta=10.0)
        self.assertEqual((out_b["theta"], out_b["eps"], out_b["w0w1"]), (1.02, 5.0, 0.8))

    def test_uncertainty_schema_and_rms_identity(self):
        grid = _toy_grid()
        r = np.array([0.90, 0.82, 0.70, 0.65, 0.50, 0.40, 0.35, 0.30, 0.25, 0.20])
        out_base = infer_from_scores(r, grid, decision="window", weighting="exp",
                                     k=5, beta=15.0, emit_sigma=False)
        out_full = infer_from_scores(r, grid, decision="window", weighting="exp",
                                     k=5, beta=15.0, emit_sigma=True)
        self.assertEqual(validate([out_base], ["x"]), BASE)
        self.assertEqual(validate([out_full], ["x"]), FULL)
        for v in out_full.values():
            self.assertIs(type(v), float)
            self.assertTrue(math.isfinite(v))

        # Verify RMS^2(a) = Var_q(z) + (mean_q - a)^2 identity.
        q = full_posterior(r, beta=15.0, family="linear")
        ts, es, ws = action_rms_sigmas(out_full["theta"], out_full["eps"],
                                       out_full["w0w1"], q, grid)
        self.assertAlmostEqual(ts, out_full["theta_sigma"], places=15)
        for arr, act, sig in [(grid.thetas, out_full["theta"], ts),
                              (grid.epss, out_full["eps"], es),
                              (grid.w0w1s, out_full["w0w1"], ws)]:
            mu = float(np.sum(q * arr))
            var = float(np.sum(q * (arr - mu) ** 2))
            self.assertAlmostEqual(sig ** 2, var + (mu - act) ** 2, places=14)
        conf = near_hit_confidence(out_full["theta"], out_full["eps"], out_full["w0w1"], q, grid)
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)

    def test_temperature_fitting_interior_and_boundaries(self):
        rng = np.random.default_rng(123)
        # Interior case: true class usually highest, sometimes 2nd.
        n, c = 200, 10
        R = rng.uniform(0.2, 0.8, size=(n, c))
        y = rng.integers(0, c, size=n)
        for i in range(n):
            R[i, y[i]] = 0.85 if i % 4 != 0 else 0.72
        res = fit_temperature(R, y, family="linear", bounds=(0.0, 5000.0))
        self.assertEqual(res["boundary"], "interior")
        self.assertGreater(res["beta"], 0.0)
        self.assertLess(res["beta"], 5000.0)
        self.assertLess(abs(res["grad_at_opt"]), 1e-10)
        self.assertLess(res["nll"], res["nll_at_zero"])
        self.assertAlmostEqual(res["beta"], res["minimize_scalar_beta"], places=5)

        # Lower boundary case: true class always lowest.
        R_bad = np.ones((20, 5))
        y_bad = np.zeros(20, dtype=int)
        R_bad[:, 0] = 0.0
        res_lo = fit_temperature(R_bad, y_bad, family="linear", bounds=(0.0, 100.0))
        self.assertEqual(res_lo["boundary"], "lower")
        self.assertEqual(res_lo["beta"], 0.0)

        # Upper boundary case: true class strictly highest on every observation.
        R_perf = np.zeros((20, 5))
        R_perf[:, 0] = 0.5
        res_hi = fit_temperature(R_perf, y_bad, family="linear", bounds=(0.0, 100.0))
        self.assertEqual(res_hi["boundary"], "upper")
        self.assertEqual(res_hi["beta"], 100.0)

    def test_training_parity_determinism_and_order_independence(self):
        # Use indices 0..2 from the predeclared 0..11 timing/parity subset.
        samples = []
        for idx in range(3):
            s, _ = training(idx)
            ro = {k: v.copy() for k, v in s.items()}
            for arr in ro.values():
                arr.flags.writeable = False
            samples.append(ro)

        base = Baseline()
        pred_w1 = build(
            {"decision": "window", "weighting": "exp", "k": 1, "beta": 10.0, "emit_sigma": False},
            seed=31,
            files={},
        )
        pred_w5 = build(
            {"decision": "window", "weighting": "exp", "k": 5, "beta": 25.0, "emit_sigma": True},
            seed=31,
            files={},
        )

        # Exact top-1 parity with Baseline.predict
        for s in samples:
            p_base = base.predict(s["didv"], s["gate"])
            p_w1 = pred_w1(s)
            self.assertEqual(p_w1, {k: float(p_base[k]) for k in ("theta", "eps", "w0w1")})

        # Determinism & order independence on window5
        fwd = [pred_w5(s) for s in samples]
        rev = [pred_w5(s) for s in reversed(samples)]
        self.assertEqual(fwd, list(reversed(rev)))
        self.assertEqual(validate(fwd, ["s0", "s1", "s2"]), FULL)

    def test_all_variant_configs_schema_and_execution(self):
        expected = [
            ("window5", FULL),
            ("uniform5", BASE),
            ("proportional5", BASE),
            ("vote5", FULL),
            ("window2", FULL),
            ("window3", FULL),
            ("window86", FULL),
            ("profile5", FULL),
        ]
        cfg_dir = Path("configs/a2")
        if not cfg_dir.is_dir():
            self.skipTest("configs/a2 not present in isolated worker cwd")
        sample, _ = training(0)
        ro = {k: v.copy() for k, v in sample.items()}
        for arr in ro.values():
            arr.flags.writeable = False
        for name, expected_schema in expected:
            cfg = json.loads((cfg_dir / f"{name}.json").read_text())
            self.assertEqual(cfg["seed"], 31)
            self.assertTrue(cfg["plan"].strip())
            self.assertEqual(cfg.get("files", {}), {})
            pred = build(cfg["params"], cfg["seed"], {})
            out = pred(ro)
            self.assertEqual(validate([out], ["s0"]), expected_schema)


if __name__ == "__main__":
    unittest.main()
