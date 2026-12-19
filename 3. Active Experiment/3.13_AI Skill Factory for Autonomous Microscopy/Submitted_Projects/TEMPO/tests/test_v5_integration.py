"""Tests added with the V5 / benchmark-compatibility integration. GENUINE = reads recorded files; SYNTHETIC = scripted model."""
import csv
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

from tests.helpers import ROOT, GOOD_EUC, GOOD_EUC_RENAMED, BAD_SYNTAX, synthetic_behaviour
from factory import config, diagnosis, knowledge
from factory.compat_repair import current_target, retarget
from factory.config import Budget
from factory.exporter import check_skill_file
from factory.loop import Factory
from factory.providers import ScriptedProvider
from factory.sandbox import check_kernel
from factory.simulator import SyntheticBackend, folder_hashes

C2_KERNEL = (ROOT / "experiments/refined_factory/records/full-01/center_c2_aperture/3/kernel.txt").read_text()


class RecordingProvider(ScriptedProvider):
    def __init__(self, replies):
        super().__init__(replies)
        self.prompts = []

    def complete(self, prompt, **kw):
        self.prompts.append((kw.get("purpose"), prompt))
        return super().complete(prompt, **kw)


class TestReleases(unittest.TestCase):
    """GENUINE: hashes of the three releases and the V5 headline numbers."""

    def test_v5_hashes_match_teammate_manifest(self):
        want = {l.split()[1].split("/")[-1][:-3]: l.split()[0] for l in (ROOT / "releases/V5/SHA256SUMS").read_text().splitlines()}
        self.assertEqual(folder_hashes(ROOT / "releases/V5/skills"), want)
        self.assertEqual(want["find_particles"], "9da080431f905263b92ae2b6e63b8205e25e610c5e6fb8b79f1059807d8436b7")

    def test_submission_is_v51_and_only_c2_differs_from_v5(self):
        s, v5 = folder_hashes(ROOT / "skills"), folder_hashes(ROOT / "releases/V5/skills")
        self.assertEqual(s, folder_hashes(ROOT / "releases/V5.1-public/skills"))
        self.assertEqual(sorted(k for k in s if s[k] != v5[k]), ["center_c2_aperture"])

    def test_v5_numbers(self):
        sh = json.loads((ROOT / "results/v4_v5_shared_groups.json").read_text())
        self.assertAlmostEqual(sh["v4_mean"], 0.979848, places=6)
        self.assertAlmostEqual(sh["v5_mean"], 0.979498, places=6)
        self.assertAlmostEqual(sh["v5_six_session_mean"], 0.979852, places=6)
        rows = list(csv.DictReader(open(ROOT / "results/v5_integrated_sessions.csv")))
        self.assertEqual(sum(int(r["clean"]) for r in rows), 90)

    def test_all_release_skills_comply(self):
        for rel in ("V4", "V5", "V5.1-public"):
            for p in (ROOT / "releases" / rel / "skills").glob("*.py"):
                self.assertEqual(check_skill_file(p, p.stem), [], f"{rel}/{p.name}")


class TestBenchmarkProfiles(unittest.TestCase):
    def test_profile_aliases_and_commits(self):
        self.assertEqual(config.active_profile("pinned"), "pinned-d6834ac")
        self.assertEqual(config.active_profile("public"), "public-2286959")
        self.assertEqual(config.PROFILES["pinned-d6834ac"]["MLM3_Challenges"], config.PINNED["MLM3_Challenges"])

    def test_recorded_c2_kernel_is_profile_specific(self):
        """GENUINE model-written kernel: valid on the historical benchmark, rejected on public main."""
        self.assertTrue(check_kernel("center_c2_aperture", C2_KERNEL, profile="pinned")["ok"])
        r = check_kernel("center_c2_aperture", C2_KERNEL, profile="public")
        self.assertFalse(r["ok"]); self.assertEqual(r["code"], "ORACLE_MISMATCH")

    def test_retarget_is_deterministic_and_reproduces_v51(self):
        v5 = (ROOT / "releases/V5/skills/center_c2_aperture.py").read_text()
        v51 = (ROOT / "skills/center_c2_aperture.py").read_text()
        self.assertEqual(current_target(v5), (1600.0, -1200.0))
        self.assertEqual(retarget(v5, (0.0, 0.0)), v51)
        self.assertEqual(current_target(retarget(v51, (1600.0, -1200.0))), (1600.0, -1200.0))
        with self.assertRaises(ValueError):
            retarget("def run(m): pass\n", (0.0, 0.0))

    def test_calibration_records_support_the_targets(self):
        """GENUINE live calibration (2026-12-17): measured centred-aperture walk agrees with each profile constant within 15 nm."""
        for prof in config.PROFILES:
            k = knowledge.c2_calibration(prof)
            for a, b in zip(k["measured_target_nm"], k["walk_target_nm"]):
                self.assertLess(abs(a - b), 15.0, prof)


class TestDiagnosisV5(unittest.TestCase):
    def test_biased_fixed_point_on_genuine_public_failure(self):
        b = json.loads((ROOT / "experiments/compat_20261217/runs/cur_v5_c2_s1/result.json").read_text())["tasks"]["center_c2_aperture"]
        d = diagnosis.diagnose_task_result("center_c2_aperture", b)
        self.assertEqual(d["code_counts"].get("BIASED_FIXED_POINT"), 3)

    def test_no_biased_fixed_point_on_scatter(self):
        runs = [dict(seed=i, ok=False, seconds=5, error=None, start=0.3 + i, end=0.02 * i) for i in (1, 2, 3)]
        d = diagnosis.diagnose_task_result("center_c2_aperture", dict(runs=runs))
        self.assertNotIn("BIASED_FIXED_POINT", d["code_counts"])


class TestFactoryCompletionSynthetic(unittest.TestCase):
    """SYNTHETIC model replies; checks the factory's own bookkeeping."""

    def _fac(self, d, replies, **kw):
        prov = RecordingProvider(replies)
        return Factory(Path(d) / "run", prov, SyntheticBackend(synthetic_behaviour), kw.pop("budget", Budget(max_iterations=3, patience=3, max_repeats=3)),
                       base_skills=ROOT / "skills", regression_seeds=[], log=lambda *_: None, **kw), prov

    def test_rejected_candidates_record_zero_simulator_time(self):
        with tempfile.TemporaryDirectory() as d:
            fac, _ = self._fac(d, [BAD_SYNTAX, "def choose(xs, ys):\n    return 0\n", GOOD_EUC])
            fac.run_task("eucentric_height")
            c = fac.memory.for_task("eucentric_height")
            self.assertEqual([x["simulator_time_s"] for x in c[:2]], [0.0, 0.0])
            self.assertIsNotNone(c[1]["sandbox_time_s"])
            self.assertGreater(c[2]["simulator_time_s"], 0)
            self.assertEqual(c[2]["profile"], config.DEFAULT_PROFILE)

    def test_behavioural_duplicate_is_not_simulated(self):
        lines = GOOD_EUC.splitlines()
        alt = "\n".join([lines[0], "    unused_marker = 0"] + lines[1:])      # different text/AST, identical outputs
        with tempfile.TemporaryDirectory() as d:
            fac, _ = self._fac(d, [GOOD_EUC, alt], budget=Budget(max_iterations=2, patience=3, max_repeats=3, target_score=2.0), feedback="none")
            fac.run_task("eucentric_height")
            c = fac.memory.for_task("eucentric_height")
            self.assertNotEqual(c[0]["canonical_hash"], c[1]["canonical_hash"])
            self.assertEqual(c[1]["status"], "duplicate")
            self.assertIn("behaviourally equivalent", c[1]["failure_reason"])
            self.assertEqual(c[1]["simulator_time_s"], 0.0)

    def test_propose_prompt_is_wired_into_generation(self):
        with tempfile.TemporaryDirectory() as d:
            fac, prov = self._fac(d, ["- use parallax proportional to height", GOOD_EUC], propose=True, budget=Budget(max_iterations=1, patience=3))
            fac.run_task("eucentric_height")
            purposes = [p for p, _ in prov.prompts]
            self.assertEqual(purposes[:2], ["propose", "generate"])
            self.assertIn("parallax proportional to height", prov.prompts[1][1])
            self.assertIn("v4_failure_categories", prov.prompts[0][1])       # knowledge base reached the prompt
            self.assertIsNotNone(fac.memory.for_task("eucentric_height")[0]["proposal"])

    def test_llm_hypotheses_only_rerank_known_codes(self):
        with tempfile.TemporaryDirectory() as d:
            fac, prov = self._fac(d, [])
            parent = dict(candidate_id="x", source="def choose(xs, ys):\n    return 0\n")
            diag = [dict(code="A_CODE"), dict(code="B_CODE")]
            prov.replies = ['{"ranked_hypotheses":[{"code":"INVENTED","reason":"r"},{"code":"B_CODE","reason":"likely","test":"t"}]}']
            out = fac._rank_hypotheses("eucentric_height", parent, diag, 1)
            self.assertEqual([x["code"] for x in out], ["B_CODE", "A_CODE"])
            self.assertEqual([h["code"] for h in parent["llm_hypotheses"]["ranked"]], ["B_CODE"])

    def test_ancestry_and_rejected_never_selected(self):
        with tempfile.TemporaryDirectory() as d:
            fac, _ = self._fac(d, [BAD_SYNTAX, "def choose(xs, ys):\n    return 0\n"], budget=Budget(max_iterations=2, patience=3))
            out = fac.run_task("eucentric_height")
            self.assertEqual(out["selected"]["source"], "baseline")      # nothing promoted -> the baseline stays
            ids = [c["candidate_id"] for c in fac.memory.for_task("eucentric_height")]
            self.assertEqual(fac.memory.ancestry(ids[-1])[0], ids[-1])


class TestKnowledgeBoundary(unittest.TestCase):
    def test_per_seed_labels_never_reach_prompts(self):
        for t in config.PROFILES and ("find_particles", "center_c2_aperture", "raster_count"):
            txt = knowledge.observations(t)
            self.assertNotIn("cacheDev_", txt)          # scene ids of benchmark_examples.json
            self.assertNotIn('"true":', txt)

    def test_runtime_skills_never_import_factory_or_support(self):
        for p in (ROOT / "skills").glob("*.py"):
            s = p.read_text()
            for bad in ("factory", "factory_support", "benchmark_examples", "anthropic", "twin.", "mlm3"):
                self.assertNotIn(bad, s, p.name)


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("scipy") and importlib.util.find_spec("skimage"),
                     "numpy/scipy/scikit-image not installed in this interpreter")
class TestSkillsImportWithoutLLM(unittest.TestCase):
    """Imports every exported skill with a STUB AutoScript package and no network/LLM modules available."""

    def test_import_and_metadata(self):
        stub = types.ModuleType("autoscript_tem_microscope_client")
        for sub in ("structures", "enumerations"):
            m = types.ModuleType(f"autoscript_tem_microscope_client.{sub}")
            m.__getattr__ = lambda name: type(name, (), {"__init__": lambda self, *a, **k: None})
            sys.modules[f"autoscript_tem_microscope_client.{sub}"] = m
        sys.modules.setdefault("autoscript_tem_microscope_client", stub)
        before = set(sys.modules)
        for p in sorted((ROOT / "skills").glob("*.py")):
            spec = importlib.util.spec_from_file_location("sk_" + p.stem, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertEqual(mod.SKILL["task"], p.stem)
            self.assertTrue(callable(mod.run))
        new = set(sys.modules) - before
        self.assertFalse([m for m in new if m.split(".")[0] in ("anthropic", "urllib3", "requests", "http", "socket", "factory")])


if __name__ == "__main__":
    unittest.main()


class TestTempoDashboardBuild(unittest.TestCase):
    """The dashboard is rebuilt from repository files; the embedded numbers must equal the recomputed ones."""
    def test_build_matches_results(self):
        import re, tempfile
        from pathlib import Path
        from factory import dashboard_v5
        with tempfile.TemporaryDirectory() as d:
            old, dashboard_v5.OUT = dashboard_v5.OUT, Path(d) / "t.html"
            try:
                s = dashboard_v5.build().read_text()
            finally:
                dashboard_v5.OUT = old
        D = json.loads(re.search(r"const D=(\{.*?\});\nconst \$=", s, re.S).group(1).replace("<\\/", "</"))
        ps = D["paired_summary"]
        self.assertEqual((ps["n"], ps["v4_pass"], ps["v5_pass"]), (72, 67, 72))
        self.assertEqual(len(D["usage"]), 15)
        self.assertEqual(len(D["provenance"]), 5)
        self.assertTrue(s.startswith("<!doctype html>") and "<title>TEMPO" in s)
        self.assertIsNone(re.search(r'(?:src|href)\s*=\s*"https?://', s))
