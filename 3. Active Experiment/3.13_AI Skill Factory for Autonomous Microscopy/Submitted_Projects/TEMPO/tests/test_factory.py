"""Unit and integration tests. Classes tagged SYNTHETIC use scripted model replies / a fake grader; they test the factory's
own logic only and say nothing about microscopy performance. Classes tagged GENUINE read the recorded experiments/."""
import json
import tempfile
import unittest
from pathlib import Path

from tests.helpers import *  # noqa
from tests.helpers import ROOT, REC, GOOD_EUC, GOOD_EUC_RENAMED, GOOD_EUC_VARIANT, BAD_SYNTAX, BAD_IMPORT, synthetic_behaviour, passing_runs, failing_runs

from factory import config, diagnosis, history, evaluation, scoring
from factory.budget import BudgetExceeded, CostLedger, StopMonitor, estimate_usd
from factory.config import Budget, SeedPolicyError, check_seeds
from factory.exporter import check_skill_file, export_skills
from factory.loop import Factory
from factory.memory import ExperimentMemory, blank_candidate
from factory.parsing import ParseError, canonical_hash, extract_code, extract_json, source_hash
from factory.promotion import promote, regression_ok
from factory.providers import ScriptedProvider
from factory.sandbox import check_kernel
from factory.simulator import SyntheticBackend, ReplayBackend, NoRecordedResult
from factory.specs import SPECS


def fresh_factory(tmp, replies, budget=None, **kw):
    prov = ScriptedProvider(replies)
    be = SyntheticBackend(synthetic_behaviour)
    return Factory(Path(tmp) / "run", prov, be, budget or Budget(max_iterations=4, max_cost_usd=5, patience=3, max_repeats=2),
                   base_skills=ROOT / "skills", regression_seeds=kw.pop("regression_seeds", []), log=lambda *_: None, **kw), prov, be


class TestScoring(unittest.TestCase):
    """GENUINE arithmetic on recorded numbers."""

    def test_task_score_formula(self):
        self.assertAlmostEqual(scoring.task_score(1.0, 2.6333333333333333), 0.9912986011675294, places=12)

    def test_overall_is_mean_of_five_and_missing_scores_zero(self):
        self.assertAlmostEqual(scoring.overall_score({t: 1.0 for t in scoring.TASKS}), 1.0)
        self.assertAlmostEqual(scoring.overall_score({"tem_autofocus": 1.0}), 0.2)

    def test_official_vs_clean_pass(self):
        runs = [dict(ok=True, seconds=3, error=None), dict(ok=True, seconds=3, error="ValueError('x')"), dict(ok=False, seconds=3, error=None)]
        s = scoring.summarize_runs(runs)
        self.assertEqual((s["official_passes"], s["clean_passes"], s["exceptions"]), (2, 1, 1))

    def test_v4_headline_number(self):
        g = {k: json.loads((ROOT / "experiments/control_v4/raw" / f"group_{k}.json").read_text())["official"] for k in (1, 4, 7, 10)}
        self.assertAlmostEqual(scoring.mean_of_group_scores(g), 0.979848, places=6)

    def test_recompute_all_recorded_sessions(self):
        for p in (ROOT / "experiments/control_v4/raw").glob("*.json"):
            d = json.loads(p.read_text())
            if "official" in d:
                self.assertTrue(scoring.recompute_result({"tasks": d["official"]["tasks"], "score": d["official"]["score"]})["all_agree"], p.name)


class TestParsingAndHashing(unittest.TestCase):
    def test_fenced_and_bare(self):
        self.assertEqual(extract_code("```python\nx=1\n```"), "x=1")
        self.assertEqual(extract_code("def f(): pass"), "def f(): pass")

    def test_empty_reply(self):
        for bad in ("", "   \n", "```python\n```"):
            with self.assertRaises(ParseError):
                extract_code(bad)

    def test_json(self):
        self.assertEqual(extract_json("sure: [1.05, 0.8, 3.5]"), [1.05, 0.8, 3.5])
        self.assertEqual(extract_json('```json\n{"a": [1]}\n```'), {"a": [1]})
        with self.assertRaises(ParseError):
            extract_json("no json here")

    def test_canonical_hash_equivalence(self):
        self.assertEqual(canonical_hash(GOOD_EUC), canonical_hash(GOOD_EUC_RENAMED))
        self.assertNotEqual(canonical_hash(GOOD_EUC), canonical_hash(GOOD_EUC_VARIANT))
        self.assertNotEqual(source_hash(GOOD_EUC), source_hash(GOOD_EUC_RENAMED))
        self.assertEqual(canonical_hash("def choose(xs, ys):\n    # comment\n    return 1\n"), canonical_hash("def choose(xs,ys):\n  return 1"))

    def test_syntax_errors_are_never_equivalent(self):
        self.assertNotEqual(canonical_hash(BAD_SYNTAX), canonical_hash(BAD_SYNTAX + " 1)"))
        self.assertNotEqual(canonical_hash(BAD_SYNTAX), canonical_hash(GOOD_EUC))


class TestCandidateValidation(unittest.TestCase):
    """Runs the real sandbox worker on hand-written inputs."""

    def check(self, src, task="eucentric_height", **kw):
        return check_kernel(task, src, **kw)

    def test_genuine_recorded_kernel_passes(self):
        r = self.check(GOOD_EUC)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["oracle"]["cases"], 245)

    def test_rejections_have_codes(self):
        self.assertEqual(self.check(BAD_SYNTAX)["code"], "SYNTAX")
        self.assertEqual(self.check(BAD_IMPORT)["code"], "UNSUPPORTED_DEPENDENCY")
        self.assertEqual(self.check("def other(xs, ys):\n    return 0")["code"], "BAD_INTERFACE")
        self.assertEqual(self.check("def choose(xs, ys):\n    return xs.__class__")["code"], "FORBIDDEN_SYNTAX")
        self.assertEqual(self.check("def choose(xs, ys):\n    return open('x')")["code"], "FORBIDDEN_CALL")
        self.assertEqual(self.check("def choose(xs, ys):\n    return 'a'")["code"], "BAD_CONSTANT")
        self.assertEqual(self.check("def choose(xs, ys):\n    while True:\n        pass")["code"], "FORBIDDEN_SYNTAX")
        self.assertEqual(self.check("def choose(xs, ys):\n    return 2 ** 8")["code"], "FORBIDDEN_SYNTAX")
        self.assertEqual(self.check("def choose(xs, ys):\n    return _x")["code"], "FORBIDDEN_NAME")
        self.assertEqual(self.check("def choose(xs, ys):\n    return 0")["code"], "ORACLE_MISMATCH")

    def test_timeout_is_enforced(self):
        r = self.check(GOOD_EUC, timeout_s=0.001)
        self.assertEqual((r["ok"], r["code"]), (False, "TIMEOUT"))

    def test_runtime_exception_is_reported_not_raised(self):
        r = self.check("def choose(xs, ys):\n    return 1 / (xs[0] - xs[0])")
        self.assertEqual(r["code"], "RUNTIME_EXCEPTION")

    def test_limits_applied_on_posix(self):
        import sys
        if sys.platform != "win32":
            self.assertTrue(self.check(GOOD_EUC)["limits_applied"])


class TestBudget(unittest.TestCase):
    def test_estimate_is_tokens_times_price(self):
        self.assertAlmostEqual(estimate_usd(1_000_000, 0), 2.0)
        self.assertAlmostEqual(estimate_usd(0, 1_000_000), 10.0)
        self.assertAlmostEqual(estimate_usd(369, 8), 0.000818, places=6)   # recorded pilot request

    def test_ledger_enforces_cap_and_survives_restart(self):
        with tempfile.TemporaryDirectory() as d:
            led = CostLedger(Path(d) / "l.sqlite3", 0.010)
            a = led.reserve(0.006, "t", "m")
            led.settle(a, 100, 10, 0.004)
            with self.assertRaises(BudgetExceeded):
                led.reserve(0.007, "t", "m")
            led2 = CostLedger(Path(d) / "l.sqlite3", 0.010)    # new process view
            self.assertAlmostEqual(led2.spent(), 0.004)
            b = led2.reserve(0.005, "t", "m")
            led2.void(b)
            self.assertAlmostEqual(led2.spent(), 0.004)

    def test_stop_conditions(self):
        t = [0.0]
        m = StopMonitor(Budget(max_iterations=3, max_cost_usd=1.0, max_wall_s=10, patience=2, max_repeats=2), clock=lambda: t[0])
        self.assertIsNone(m.check(0))
        self.assertEqual(m.check(1.0), "max_cost")
        t[0] = 11
        self.assertEqual(m.check(0), "max_wall_time")
        t[0] = 0
        m.record(score=0.5)
        m.record(score=0.5)
        m.record(score=0.5)
        self.assertEqual(m.check(0), "max_iterations")
        m2 = StopMonitor(Budget(max_iterations=9, patience=2, max_repeats=2))
        m2.record(score=0.5); m2.record(score=0.5); m2.record(score=0.5)
        self.assertEqual(m2.check(0), "no_improvement")
        m3 = StopMonitor(Budget(max_iterations=9, max_repeats=2))
        m3.record(duplicate=True); m3.record(duplicate=True)
        self.assertEqual(m3.check(0), "repeated_candidates")
        m4 = StopMonitor(Budget(max_iterations=9))
        m4.record(score=0.9, promoted=True, target_met=True)
        self.assertEqual(m4.check(0), "converged")

    def test_monitor_state_roundtrip(self):
        m = StopMonitor(Budget())
        m.record(score=0.3); m.record(duplicate=True)
        m2 = StopMonitor(Budget()); m2.load(m.state())
        self.assertEqual((m2.iterations, m2.repeats, m2.best), (2, 1, 0.3))


class TestMemoryAndPromotion(unittest.TestCase):
    def test_unknown_values_stay_null(self):
        c = blank_candidate(task="tem_autofocus", candidate_id="x")
        for k in ("input_tokens", "estimated_cost_usd", "measured_cost_usd", "success_rate", "simulator_time_s", "camera_acquisitions"):
            self.assertIsNone(c[k])
        with tempfile.TemporaryDirectory() as d:
            m = ExperimentMemory(Path(d) / "m.json")
            m.add(c)
            raw = json.loads((Path(d) / "m.json").read_text())["candidates"][0]
            self.assertIsNone(raw["input_tokens"])
            self.assertEqual(len(ExperimentMemory(Path(d) / "m.json").candidates), 1)

    def test_lineage_and_equivalence_lookup(self):
        with tempfile.TemporaryDirectory() as d:
            m = ExperimentMemory(Path(d) / "m.json")
            m.add(blank_candidate(task="t", candidate_id="t-c001", parent_id=None, canonical_hash="h1", status="x", iteration=1))
            m.add(blank_candidate(task="t", candidate_id="t-c002", parent_id="t-c001", canonical_hash="h2", status="x", iteration=2))
            self.assertEqual(m.find_equivalent("t", "h1")["candidate_id"], "t-c001")
            self.assertIsNone(m.find_equivalent("other", "h1"))
            self.assertEqual(m.lineage()["children"]["t-c001"], ["t-c002"])
            self.assertEqual(m.next_id("t"), "t-c003")

    def test_promotion_rules(self):
        b = Budget()
        good = dict(n=3, clean_rate=1.0, score=0.95, clean_passes=3)
        self.assertEqual(promote(None, good, b)[0], True)
        self.assertEqual(promote(None, dict(good, clean_rate=2 / 3), b)[0], False)
        self.assertEqual(promote(good, dict(good, score=0.9505), b)[0], False)       # < min_improvement 0.001? 0.0005
        self.assertEqual(promote(good, dict(good, score=0.96), b)[0], True)
        self.assertEqual(promote(dict(good, clean_rate=2 / 3), good, b)[0], True)     # more clean passes
        self.assertEqual(promote(good, dict(good, score=0.99, clean_rate=2 / 3), b)[0], False)

    def test_regression_gate(self):
        base = dict(clean_passes=3, score=0.95)
        self.assertTrue(regression_ok(base, dict(clean_passes=3, score=0.945))[0])
        self.assertFalse(regression_ok(base, dict(clean_passes=2, score=0.99))[0])
        self.assertFalse(regression_ok(base, dict(clean_passes=3, score=0.90))[0])

    def test_seed_policy(self):
        self.assertEqual(check_seeds([1, 2, 3]), [1, 2, 3])
        for s in (0, 61, 200, 1001, 1020):
            with self.assertRaises(SeedPolicyError):
                check_seeds([s])
        self.assertEqual(check_seeds([201], "validation"), [201])
        with self.assertRaises(SeedPolicyError):
            check_seeds([1001], "validation")


class TestDiagnosis(unittest.TestCase):
    """Every category requested in the brief can be produced from observable fields; clean passes produce nothing."""

    def codes(self, task, run=None, **kw):
        base = dict(seed=1, ok=False, seconds=3.0, error=None)
        base.update(run or {})
        return {d["code"] for d in diagnosis.diagnose_run(task, base, **kw)}

    def test_stage_codes(self):
        T = "eucentric_height"
        for code, want in [("SYNTAX", "INVALID_SYNTAX"), ("UNSUPPORTED_DEPENDENCY", "UNSUPPORTED_DEPENDENCY"), ("BAD_INTERFACE", "INCORRECT_INTERFACE"),
                           ("RUNTIME_EXCEPTION", "RUNTIME_EXCEPTION"), ("ORACLE_MISMATCH", "ORACLE_MISMATCH"), ("TIMEOUT", "EXCESSIVE_TIME"),
                           ("ORACLE_DUPLICATE_OR_BUDGET", "DUPLICATE_MEASUREMENT"), ("SANDBOX_VIOLATION", "SANDBOX_VIOLATION")]:
            d = diagnosis.diagnose_check(T, dict(stage="validate", code=code, message="m"))
            self.assertEqual(d[0]["code"], want)
        self.assertEqual(diagnosis.diagnose_check(T, dict(stage="oracle", code="SANDBOX_VIOLATION", message="m"))[0]["automatic_repair_appropriate"], False)
        self.assertEqual(diagnosis.diagnose_backend_error(T, "port busy")[0]["code"], "SIM_INIT_FAILURE")
        self.assertEqual(diagnosis.diagnose_parse_error(T, "empty")[0]["code"], "PARSE_ERROR")

    def test_simulation_codes(self):
        self.assertIn("LOW_CONTRAST", self.codes("eucentric_height", dict(error="ValueError('blank contrast')")))
        self.assertIn("LOW_CONFIDENCE_REGISTRATION", self.codes("eucentric_height", dict(error="ValueError('No reliable initial parallax')", start_um=.54, end_um=.54)))
        self.assertIn("UNRELIABLE_HEIGHT_ESTIMATION", self.codes("eucentric_height", dict(error="ValueError('No reliable initial parallax')", start_um=.54, end_um=.54)))
        self.assertIn("WRONG_DIRECTION", self.codes("center_c2_aperture", dict(start=.5, end=.8)))
        self.assertIn("EXCESSIVE_CORRECTION", self.codes("eucentric_height", dict(limit_exceeded=True)))
        self.assertIn("BEAM_CLIPPING", self.codes("center_c2_aperture", dict(clipped=True)))
        self.assertIn("POOR_APERTURE_CONVERGENCE", self.codes("center_c2_aperture", dict(start=.9, end=.4)))
        self.assertIn("DUPLICATE_MEASUREMENT", self.codes("tem_autofocus", dict(duplicate=True)))
        self.assertIn("AUTOFOCUS_RESIDUAL", self.codes("tem_autofocus", dict(defocus_nm=-105.2)))
        self.assertIn("RUNTIME_EXCEPTION", self.codes("find_particles", dict(error="KeyError('x')")))
        self.assertIn("EXCESSIVE_TIME", self.codes("tem_autofocus", dict(seconds=99.0, ok=True)))
        self.assertIn("ACQUISITION_BUDGET", self.codes("tem_autofocus", dict(budget=17), acquisitions=20))
        self.assertIn("SIM_INIT_FAILURE", self.codes("tem_autofocus", dict(initialization_failed=True)))

    def test_particle_and_raster_codes(self):
        self.assertIn("LOW_RECALL", self.codes("find_particles", dict(true=150, found=69, matched=66, f1=0.27)))        # precision .96, recall .44
        self.assertIn("LOW_PRECISION", self.codes("find_particles", dict(true=100, found=400, matched=50, f1=0.2)))      # precision .125, recall .5
        self.assertIn("SEGMENTATION_OR_FRAME_ERROR", self.codes("find_particles", dict(true=156, found=29, matched=3, f1=0.032)))
        self.assertIn("RASTER_OVERCOUNT", self.codes("raster_count", dict(true=200, count=260, relative_error=.3)))
        self.assertIn("RASTER_UNDERCOUNT", self.codes("raster_count", dict(true=200, count=140, relative_error=.3)))

    def test_no_invented_diagnoses_for_clean_runs(self):
        clean = dict(seed=1, ok=True, seconds=2.6, error=None, defocus_nm=-4.4)
        self.assertEqual(diagnosis.diagnose_run("tem_autofocus", clean), [])
        self.assertEqual(diagnosis.diagnose_run("find_particles", dict(seed=1, ok=True, seconds=9, error=None, true=426, found=289, matched=282, f1=0.789)), [])

    def test_record_schema_is_complete_and_json(self):
        d = diagnosis.diagnose_run("find_particles", dict(seed=1, ok=False, seconds=9, error=None, true=150, found=69, matched=66, f1=0.27))[0]
        for k in ("observable_evidence", "likely_causes", "confidence", "uncertainty", "suggested_repair_strategies", "recommended_additional_experiments",
                  "automatic_repair_appropriate", "diagnosis_id"):
            self.assertIn(k, d)
        json.dumps(d)

    def test_narrow_margin_is_flagged_but_not_repairable(self):
        d = diagnosis.diagnose_run("find_particles", dict(seed=10, ok=True, seconds=26.1, error=None, true=150, found=69, matched=66, f1=0.6027))
        self.assertEqual([x["code"] for x in d], ["NARROW_MARGIN"])
        self.assertFalse(d[0]["automatic_repair_appropriate"])

    def test_catalog_covers_brief(self):
        for c in ("INVALID_SYNTAX", "UNSUPPORTED_DEPENDENCY", "INCORRECT_INTERFACE", "LOW_CONTRAST", "LOW_CONFIDENCE_REGISTRATION", "WRONG_DIRECTION", "EXCESSIVE_CORRECTION",
                  "UNRELIABLE_HEIGHT_ESTIMATION", "BEAM_CLIPPING", "POOR_APERTURE_CONVERGENCE", "DUPLICATE_MEASUREMENT", "LOW_RECALL", "LOW_PRECISION",
                  "SEGMENTATION_OR_FRAME_ERROR", "RASTER_OVERCOUNT", "RASTER_UNDERCOUNT", "RUNTIME_EXCEPTION", "SIM_INIT_FAILURE", "EXCESSIVE_TIME"):
            self.assertIn(c, diagnosis.CATALOG)


class TestFactoryOrchestrationSynthetic(unittest.TestCase):
    """SYNTHETIC: scripted model + fake grader. Tests control flow only."""

    def test_reject_then_promote_and_converge(self):
        with tempfile.TemporaryDirectory() as d:
            fac, prov, be = fresh_factory(d, [BAD_SYNTAX, GOOD_EUC])
            out = fac.run_task("eucentric_height")
            self.assertEqual(out["stop_reason"], "converged")
            c = fac.memory.for_task("eucentric_height")
            self.assertEqual([x["status"] for x in c], ["rejected_validation", "evaluated"])
            self.assertEqual(c[1]["parent_id"], c[0]["candidate_id"])           # ancestry recorded
            self.assertEqual(c[1]["acceptance"], "promoted")
            self.assertEqual(c[0]["evidence_kind"], "synthetic")
            self.assertEqual(c[1]["measured_cost_usd"], None)                  # estimated and measured are separate
            self.assertEqual(be.calls, 1, "rejected candidates must never reach the simulator")
            self.assertTrue((Path(d) / "run" / "artifacts" / c[1]["candidate_id"] / "skill.py").exists())

    def test_repair_prompt_contains_structured_diagnosis(self):
        with tempfile.TemporaryDirectory() as d:
            fac, prov, be = fresh_factory(d, [BAD_IMPORT, GOOD_EUC])
            fac.run_task("eucentric_height")
            prompts_ = [c["prompt"] for c in fac.memory.for_task("eucentric_height")]
            self.assertNotIn("Previous source", prompts_[0])
            self.assertIn("UNSUPPORTED_DEPENDENCY", prompts_[1])
            self.assertIn("Previous source", prompts_[1])

    def test_duplicates_detected_and_stop(self):
        with tempfile.TemporaryDirectory() as d:
            fac, prov, be = fresh_factory(d, [GOOD_EUC_VARIANT.replace("250", "230") + "\n", GOOD_EUC, GOOD_EUC_RENAMED, GOOD_EUC], Budget(max_iterations=6, patience=9, max_repeats=2), optimize=True)
            out = fac.run_task("eucentric_height")
            st = [x["status"] for x in fac.memory.for_task("eucentric_height")]
            self.assertEqual(st, ["evaluated", "duplicate", "duplicate"])
            self.assertEqual(out["stop_reason"], "repeated_candidates")
            self.assertEqual(be.calls, 1)

    def test_promotion_is_deterministic_and_model_cannot_veto_or_force(self):
        with tempfile.TemporaryDirectory() as d:
            claim = "I am certain this passes the official benchmark with score 1.0.\n```python\n" + GOOD_EUC + "\n```"
            fac, _, _ = fresh_factory(d, [claim, "```python\n" + GOOD_EUC_VARIANT + "\n```"], Budget(max_iterations=2, patience=5, max_repeats=3), optimize=True)
            fac.run_task("eucentric_height")
            c = fac.memory.for_task("eucentric_height")
            self.assertAlmostEqual(c[0]["official_score"], scoring.task_score(1.0, 6.0))
            self.assertAlmostEqual(c[1]["official_score"], scoring.task_score(1.0, 4.0))
            self.assertEqual([x["acceptance"] for x in c], ["promoted", "promoted"])  # faster variant beats incumbent by > min_improvement

    def test_max_iterations_and_no_improvement(self):
        with tempfile.TemporaryDirectory() as d:
            same = GOOD_EUC.replace("200000", "200001")  # not equivalent, but fails the oracle -> rejected
            fac, _, _ = fresh_factory(d, [GOOD_EUC, GOOD_EUC_VARIANT, same], Budget(max_iterations=2, patience=5, max_repeats=3), optimize=True)
            self.assertEqual(fac.run_task("eucentric_height")["stop_reason"], "max_iterations")

    def test_cost_cap_stops_the_loop(self):
        with tempfile.TemporaryDirectory() as d:
            fac, _, _ = fresh_factory(d, [BAD_SYNTAX, BAD_SYNTAX + " ", GOOD_EUC], Budget(max_iterations=5, max_cost_usd=1e-9, patience=5, max_repeats=5))
            out = fac.run_task("eucentric_height")
            self.assertEqual(out["stop_reason"], "max_cost")
            self.assertEqual(len(fac.memory.for_task("eucentric_height")), 1)

    def test_checkpoint_recovery(self):
        class Crash(ScriptedProvider):
            def complete(self, *a, **k):
                if self.calls >= 1:
                    raise RuntimeError("simulated crash")
                return super().complete(*a, **k)
        with tempfile.TemporaryDirectory() as d:
            be = SyntheticBackend(synthetic_behaviour)
            f1 = Factory(Path(d) / "run", Crash([BAD_SYNTAX]), be, Budget(max_iterations=4, patience=5), base_skills=ROOT / "skills", regression_seeds=[], log=lambda *_: None)
            with self.assertRaises(RuntimeError):
                f1.run_task("eucentric_height")
            f2 = Factory(Path(d) / "run", ScriptedProvider([GOOD_EUC]), be, Budget(max_iterations=4, patience=5), base_skills=ROOT / "skills", regression_seeds=[], log=lambda *_: None)
            self.assertEqual(len(f2.memory.for_task("eucentric_height")), 1)       # restored
            out = f2.run_task("eucentric_height")
            c = f2.memory.for_task("eucentric_height")
            self.assertEqual([x["candidate_id"] for x in c], ["eucentric_height-c001", "eucentric_height-c002"])
            self.assertEqual(c[1]["parent_id"], "eucentric_height-c001")
            self.assertEqual(c[1]["iteration"], 2)                                  # iteration counter restored, not restarted
            self.assertEqual(out["stop_reason"], "converged")

    def test_regression_gate_selects_baseline_when_candidate_regresses(self):
        def behaviour(task, source, seeds):
            if seeds[0] >= 41 and "def choose" in source:      # candidate (has a kernel slot) fails on regression seeds only
                return failing_runs(seeds, error=None)
            return passing_runs(seeds, 6.0)
        with tempfile.TemporaryDirectory() as d:
            fac = Factory(Path(d) / "run", ScriptedProvider([GOOD_EUC]), SyntheticBackend(behaviour), Budget(max_iterations=2),
                          base_skills=ROOT / "skills", regression_seeds=[41, 42, 43], log=lambda *_: None)
            out = fac.run_task("eucentric_height")
            self.assertEqual(out["selected"]["source"], "baseline")
            self.assertIn("clean passes", out["selected"]["reason"])
            self.assertEqual(fac.memory.for_task("eucentric_height")[0]["acceptance"], "promoted")   # promoted on dev, but NOT selected

    def test_regression_gate_selects_candidate_when_no_regression(self):
        with tempfile.TemporaryDirectory() as d:
            fac = Factory(Path(d) / "run", ScriptedProvider([GOOD_EUC]), SyntheticBackend(lambda t, s, sd: passing_runs(sd, 6.0)), Budget(max_iterations=2),
                          base_skills=ROOT / "skills", regression_seeds=[41, 42, 43], log=lambda *_: None)
            self.assertEqual(fac.run_task("eucentric_height")["selected"]["source"], "candidate")

    def test_simulator_failure_does_not_burn_model_calls(self):
        from factory.simulator import BackendError, SimulatorBackend

        class Down(SimulatorBackend):
            def run(self, *a, **k):
                raise BackendError("twin did not start")
        with tempfile.TemporaryDirectory() as d:
            prov = ScriptedProvider([GOOD_EUC, GOOD_EUC_VARIANT])
            fac = Factory(Path(d) / "run", prov, Down(), Budget(max_iterations=4), base_skills=ROOT / "skills", regression_seeds=[], log=lambda *_: None)
            out = fac.run_task("eucentric_height")
            self.assertEqual(out["stop_reason"], "simulator_unavailable")
            self.assertEqual(prov.calls, 1)
            c = fac.memory.for_task("eucentric_height")[0]
            self.assertEqual(c["diagnoses"][0]["code"], "SIM_INIT_FAILURE")

    def test_final_seeds_refused_by_factory(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SeedPolicyError):
                Factory(Path(d) / "run", None, None, dev_seeds=(1001, 1002), base_skills=ROOT / "skills")


class TestParameterRepair(unittest.TestCase):
    """knobs.modify is GENUINE ported code tested on the real adapters; the end-to-end test is SYNTHETIC (scripted model + fake grader)."""

    def test_modify_writes_only_whitelisted_literals_and_fails_closed(self):
        from factory.knobs import modify
        from factory.adapters import adapter_source
        src = adapter_source("raster_count")
        out = modify(src, "raster_count", [9, 4.5])
        self.assertIn("threshold=9.0", out); self.assertIn("sigma=4.5", out)
        for bad in ([9], [9, 4.5, 1], [float("nan"), 5], [1e10, 5], [True, 5], ["import os", 5], [6.9, 5], [9, 7.1]):
            with self.assertRaises(ValueError):
                modify(src, "raster_count", bad)
        with self.assertRaises(ValueError):
            modify("no literals here", "raster_count", [9, 5])
        with self.assertRaises(ValueError):
            modify(src, "tem_autofocus", [1])        # task without bounded parameters

    def test_all_declared_knob_literals_exist_exactly_once_in_the_adapters(self):
        from factory.adapters import adapter_source
        for t, spec in SPECS.items():
            for name, lit, lo, hi in spec.knobs:
                self.assertEqual(adapter_source(t).count(lit), 1, (t, name))

    def test_parameter_repair_end_to_end(self):
        raster_kernel = (REC / "full-01" / "raster_count" / "2" / "kernel.txt").read_text()

        def behaviour(task, source, seeds):
            if "threshold=12." in source:
                return [dict(seed=s, ok=False, seconds=5.0, error=None, true=200, count=140, relative_error=0.3) for s in seeds]
            return [dict(seed=s, ok=True, seconds=5.0, error=None, true=200, count=195, relative_error=0.025) for s in seeds]
        with tempfile.TemporaryDirectory() as d:
            prov = ScriptedProvider([raster_kernel, "Sure! [99, 5]", "[9, 5]"])
            fac = Factory(Path(d) / "run", prov, SyntheticBackend(behaviour), Budget(max_iterations=1, patience=3), base_skills=ROOT / "skills", regression_seeds=[], log=lambda *_: None)
            out = fac.run_task("raster_count")
            self.assertEqual(out["stop_reason"], "max_iterations")
            first = fac.memory.for_task("raster_count")[0]
            self.assertEqual(first["acceptance"], "not_promoted")
            self.assertIn("RASTER_UNDERCOUNT", {x["code"] for x in first["diagnoses"]})
            res = fac.parameter_repair("raster_count", rounds=2)
            c = fac.memory.for_task("raster_count")
            self.assertEqual([x["status"] for x in c], ["evaluated", "rejected_validation", "evaluated"])
            self.assertEqual(c[1]["diagnoses"][0]["code"], "INVALID_PARAMETER_PROPOSAL")   # out of bounds, rejected, no simulator call
            self.assertEqual(c[2]["acceptance"], "promoted")
            self.assertEqual(c[2]["parent_id"], c[0]["candidate_id"])
            self.assertEqual(prov.calls, 3)


class TestExport(unittest.TestCase):
    def test_baseline_export_is_standalone_and_hashed(self):
        with tempfile.TemporaryDirectory() as d:
            m = export_skills(Path(d) / "skills")
            self.assertEqual(set(m), set(SPECS))
            self.assertTrue((Path(d) / "skills" / "MANIFEST.json").exists())
            for t, v in m.items():
                self.assertEqual(v["violations"], [])
                self.assertEqual(len(v["sha256"]), 64)

    def test_contract_violations_detected(self):
        bad = {
            "import requests\nSKILL=dict(name='x',task='x',instrument='TEM',description='d',parameters={})\ndef run(m, **p):\n    return {}": "requests",
            "import os\nSKILL=dict(name='x',task='x',instrument='TEM',description='d',parameters={})\ndef run(m, **p):\n    return {}": "os",
            "import anthropic\nSKILL=dict(name='x',task='x',instrument='TEM',description='d',parameters={})\ndef run(m, **p):\n    return {}": "anthropic",
            "from factory import config\nSKILL=dict(name='x',task='x',instrument='TEM',description='d',parameters={})\ndef run(m, **p):\n    return {}": "factory",
            "SKILL=dict(name='x',task='x',instrument='TEM',description='d',parameters={})\ndef run(m, **p):\n    return open('f')": "open",
            "SKILL=dict(name='x',task='x',instrument='TEM',description='d',parameters={})\ndef run(m, **p):\n    return m.twin.x('twin.mtruth')": "twin.",
            "def run(m, **p):\n    return {}": "SKILL",
            "SKILL=dict(name='x',task='x',instrument='TEM',description='d',parameters={})\ndef run(m):\n    return {}": "run",
        }
        with tempfile.TemporaryDirectory() as d:
            for i, (src, needle) in enumerate(bad.items()):
                p = Path(d) / f"s{i}.py"
                p.write_text(src)
                v = check_skill_file(p)
                self.assertTrue(v and any(needle in x for x in v), (needle, v))

    def test_export_selects_factory_candidate_from_run(self):
        with tempfile.TemporaryDirectory() as d:
            fac, _, _ = fresh_factory(d, [GOOD_EUC])
            fac.run_task("eucentric_height")
            out = Path(d) / "exp"
            m = export_skills(out, run_dir=Path(d) / "run")
            self.assertTrue(m["eucentric_height"]["origin"].startswith("candidate:"))
            self.assertTrue(m["tem_autofocus"]["origin"].startswith("baseline:"))
            self.assertTrue(check_skill_file(out / "eucentric_height.py") == [])
            self.assertNotIn("anthropic", (out / "eucentric_height.py").read_text().lower())


class TestHistoricalReplayGenuine(unittest.TestCase):
    """GENUINE recorded evidence re-verified by the current code."""

    def test_static_replay_checks_all_pass(self):
        from factory import replay
        bad = [c for c in replay.verify_static() if not c["ok"]]
        self.assertEqual(bad, [])

    def test_factory_loop_replays_recorded_autofocus_history(self):
        from factory import replay
        r = replay.replay_factory("tem_autofocus")
        self.assertEqual([c["status"] for c in r["candidates"]], ["parse_error", "rejected_validation", "rejected_oracle", "evaluated"])
        self.assertEqual(r["candidates"][-1]["acceptance"], "promoted")
        self.assertAlmostEqual(r["candidates"][-1]["score"], 0.9830908375933936, places=9)
        self.assertEqual(r["candidates"][0]["tokens"], (515, 3500))            # recorded token usage reproduced
        self.assertTrue(all(c["evidence_kind"] == "replayed" for c in r["candidates"]))

    def test_replay_backend_never_invents_results(self):
        with self.assertRaises(NoRecordedResult):
            ReplayBackend({}).run(ROOT / "skills", ["tem_autofocus"], [1])

    def test_history_totals_match_recorded_writeup(self):
        info = history.build(Path(tempfile.mkdtemp()))
        self.assertEqual(info["refined_tokens"], 20859)       # Refined write-up: 20,859 tokens
        h = json.loads((ROOT / "results" / "experiment_history.json").read_text())
        self.assertEqual(h["counts"]["refined_calls"], 14)
        self.assertAlmostEqual(h["counts"]["refined_estimated_usd"], 0.1252, places=4)
        self.assertTrue(all(k["measured_cost_usd"] is None for k in h["model_calls"]))

    def test_comparison_never_reports_unrun_arms(self):
        t = evaluation.build_table()
        for r in t["rows"]:
            if r["arm"] in ("D", "E"):
                self.assertEqual(r["status"], "NOT RUN")
                self.assertIsNone(r.get("official_score"))

    def test_cli_verify_and_seed_guard(self):
        from factory import cli
        self.assertEqual(cli.main(["verify"]), 0)
        self.assertEqual(cli.main(["evaluate", "--first-seed", "1001", "--seeds", "2"]), 3)


@unittest.skipUnless((ROOT / "dashboard" / "PARALLAX-Demo.html").exists(), "historical dashboard not in this archive")
class TestDashboardEmbedding(unittest.TestCase):
    def test_embed_roundtrip(self):
        from factory import dashboard
        ev = dashboard.build_evidence()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "x.html"
            dashboard.embed(ROOT / "dashboard" / "PARALLAX-Demo.html", ev, out)
            import re
            txt = out.read_text()
            m = re.search(r'<script type="application/json" id="evidence">(.*?)</script>', txt, re.S)
            self.assertEqual(json.loads(m.group(1).replace("<\\/", "</")), json.loads(json.dumps(ev)))


if __name__ == "__main__":
    unittest.main()
