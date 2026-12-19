"""Checks for the 3.13 package that need no simulator, no network and no third-party module (Python 3 only).

    python3 -m unittest discover -s tests          (from this folder)

They check: the checksum list, the saved numbers behind the headline, the run-time rules for the skills (static
reading of the source, nothing is imported or run), which skill files are identical to which, the licence files,
and that the text carries no personal path, address or key.
"""
import ast
import collections
import hashlib
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SKILLS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(name):
    return [json.loads(line) for line in (PKG / "results" / name).read_text().splitlines() if line.strip()]


def score(runs):
    """The organisers' formula: share passed / (1 + mean seconds / 300)."""
    ok = sum(r["ok"] for r in runs) / len(runs)
    seconds = sum(r["seconds"] for r in runs) / len(runs)
    return ok / (1 + seconds / 300)


class Checksums(unittest.TestCase):
    def test_every_listed_file_matches(self):
        lines = (PKG / "SHA256SUMS").read_text().splitlines()
        self.assertGreaterEqual(len(lines), 50)
        for line in lines:
            digest, name = line.split(None, 1)
            name = name.strip().lstrip("*")
            self.assertEqual(sha(PKG / name), digest, name)

    def test_the_five_skills_are_listed(self):
        listed = (PKG / "SHA256SUMS").read_text()
        for name in SKILLS:
            self.assertIn(f"skills/{name}.py", listed)


class SubmittedNumbers(unittest.TestCase):
    """README.md and REPORT.md quote these; they are recomputed here from the raw run files."""

    def setUp(self):
        self.acc = rows("acceptance_701_714.jsonl")

    def test_judge_reproduces_the_saved_verdict(self):
        out = subprocess.run([sys.executable, str(PKG / "runner/judge.py"), str(PKG / "results/acceptance_701_714.jsonl")],
                             capture_output=True, text=True, check=True, cwd=PKG).stdout
        self.assertEqual(out.strip(), (PKG / "results/acceptance_verdict.txt").read_text().strip())
        self.assertIn("A 14/14  B 14/14", out)
        self.assertIn("B 0.9424", out)

    def test_submitted_version_25_of_25_and_score_0942(self):
        runs = [r for r in self.acc if r["set"] == "B" and 701 <= r["seed"] <= 705]
        by = collections.defaultdict(list)
        for r in runs:
            by[r["task"]].append(r)
        self.assertEqual(sorted(by), sorted(SKILLS))
        self.assertEqual(sum(r["ok"] for r in runs), 25)
        self.assertEqual(len(runs), 25)
        total = sum(score(by[t]) for t in SKILLS) / 5
        self.assertEqual(f"{total:.3f}", "0.942")

    def test_counting_skill_14_of_14_on_701_to_714(self):
        runs = [r for r in self.acc if r["set"] == "B" and r["task"] == "raster_count"]
        self.assertEqual(sorted(r["seed"] for r in runs), list(range(701, 715)))
        self.assertTrue(all(r["ok"] for r in runs))
        self.assertLessEqual(max(r["check"]["relative_error"] for r in runs), 0.15)

    def test_older_stored_axes_version_is_set_A_and_also_14_of_14(self):
        runs = [r for r in self.acc if r["set"] == "A" and r["task"] == "raster_count"]
        self.assertEqual((sum(r["ok"] for r in runs), len(runs)), (14, 14))


class OlderVersionNumbers(unittest.TestCase):
    """Never quoted as results of the submitted version. They are recomputed to keep the old claims honest."""

    def test_factory_version_against_changed_version_401_to_428(self):
        r = rows("final_401_428.jsonl")
        raster = [x for x in r if x["task"] == "raster_count"]
        self.assertEqual(len(raster), 72)  # 36 seeds, two versions
        self.assertEqual(sum(x["ok"] for x in raster if x["set"] == "old"), 19)
        self.assertEqual(sum(x["ok"] for x in raster if x["set"] == "new"), 36)
        find = [x for x in r if x["task"] == "find_particles" and x["case"] == "std"]
        self.assertEqual(sum(x["ok"] for x in find if x["set"] == "old"), 12)
        self.assertEqual(sum(x["ok"] for x in find if x["set"] == "new"), 20)
        lacey = [x for x in r if x["case"] == "MgO_lacey"]
        self.assertEqual(sum(x["ok"] for x in lacey), 0)
        self.assertEqual(len(lacey), 12)

    def test_stored_axes_version_scored_0946_on_601_to_605(self):
        text = (PKG / "results/independent_601_605.txt").read_text()
        self.assertEqual(len(re.findall(r"seed \d+\s+ok\b", text)), 25)
        self.assertIn("score 0.946", text)


class FactoryAccounting(unittest.TestCase):
    def test_calls_tokens_and_minutes_match_the_logs(self):
        calls = tin = tout = 0
        seconds = twin = 0.0
        per_skill = {}
        for name in SKILLS:
            log = [json.loads(line) for line in (PKG / "factory/logs" / f"{name}.jsonl").read_text().splitlines()]
            llm = [x for x in log if x["kind"] == "llm"]
            per_skill[name] = len(llm)
            calls += len(llm)
            tin += sum(x["input_tokens"] for x in llm)
            tout += sum(x["output_tokens"] for x in llm)
            seconds += sum(x["seconds"] for x in llm)
            twin += sum(x.get("twin_s") or 0 for x in log if x["kind"] in ("probe", "test"))
        self.assertEqual(per_skill, {"tem_autofocus": 1, "eucentric_height": 3, "center_c2_aperture": 2,
                                     "find_particles": 14, "raster_count": 14})
        self.assertEqual((calls, tin, tout), (34, 648960, 354200))
        self.assertAlmostEqual(seconds / 60, 60.7, delta=0.1)
        self.assertAlmostEqual(twin / 60, 85.3, delta=1.0)


class SkillFiles(unittest.TestCase):
    BANNED_IMPORTS = {"anthropic", "openai", "requests", "urllib", "http", "socket", "subprocess", "os", "sys", "pathlib",
                      "shutil", "tem_twin3", "mlm3", "random"}
    BANNED_NAMES = {"open", "eval", "exec", "__import__", "input"}

    def parse(self, path):
        return ast.parse(path.read_text(), filename=str(path))

    def test_runtime_rules_by_static_reading(self):
        """No language model, no hidden truth, no file or network access, no randomness in the five submitted skills."""
        for name in SKILLS:
            tree = self.parse(PKG / "skills" / f"{name}.py")
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom):
                    roots = {(node.module or "").split(".")[0]}
                else:
                    roots = set()
                self.assertFalse(roots & self.BANNED_IMPORTS, (name, roots))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, self.BANNED_NAMES, name)
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    self.assertNotEqual(node.value.id, "twin", name)

    def test_each_skill_files_itself_under_its_task(self):
        for name in SKILLS:
            tree = self.parse(PKG / "skills" / f"{name}.py")
            skill = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "SKILL")
            keys = {k.value: v for k, v in zip(skill.value.keys, skill.value.values) if isinstance(k, ast.Constant)}
            self.assertEqual(keys["task"].value, name)
            self.assertEqual(keys["instrument"].value, "TEM")
            self.assertTrue(any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body), name)

    def test_which_files_are_identical_to_which(self):
        first = PKG / "first_factory_version_16dec/skills"
        for name in ("tem_autofocus", "eucentric_height", "center_c2_aperture"):  # factory alone; same file in both versions
            self.assertEqual(sha(PKG / "skills" / f"{name}.py"), sha(first / f"{name}.py"), name)
        for name in ("find_particles", "raster_count"):  # changed afterwards by an agent outside the factory
            self.assertNotEqual(sha(PKG / "skills" / f"{name}.py"), sha(first / f"{name}.py"), name)
            self.assertEqual(sha(PKG / "earlier_versions/factory" / f"{name}.py"), sha(first / f"{name}.py"), name)

    def test_older_stored_axes_version_is_only_raster_count(self):
        self.assertEqual(sorted(p.name for p in (PKG / "earlier_versions/fixed_axes").glob("*.py")), ["raster_count.py"])

    def test_submitted_counting_skill_measures_the_axes(self):
        text = (PKG / "skills/raster_count.py").read_text()
        self.assertIn("AXES", text)
        self.assertIn("measured", text.lower())


class Licences(unittest.TestCase):
    def test_apache_text_notice_and_change_note(self):
        lic = (PKG / "third_party/EDMORE/LICENSE").read_text()
        self.assertIn("Apache License", lic)
        self.assertIn("Version 2.0, January 2004", lic)
        self.assertIn("EDMORE", (PKG / "third_party/EDMORE/NOTICE").read_text())
        head = (PKG / "runner/twin_lowmem.py").read_text().splitlines()[:4]
        self.assertTrue(any("CHANGED FILE" in line for line in head))
        self.assertTrue(any("Apache License" in line for line in head))

    def test_no_licence_is_claimed_for_our_own_code(self):
        text = (PKG / "README.md").read_text()
        self.assertIn("no licence yet", text.lower())


class Privacy(unittest.TestCase):
    PATTERNS = [r"/Users/", r"/home/\w", r"C:\\Users", r"[\w.+-]+@[\w-]+\.[a-z]{2,}", r"gh[pousr]_\w{20}", r"github_pat_",
                r"sk-[A-Za-z0-9]{20}", r"AKIA[A-Z0-9]{16}", r"-----BEGIN"]

    def test_no_personal_path_address_or_key_in_any_text_file(self):
        for path in PKG.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or path == Path(__file__).resolve():
                continue
            text = path.read_text(errors="ignore")
            for pattern in self.PATTERNS:
                for m in re.finditer(pattern, text):
                    self.fail(f"{path.relative_to(PKG)}: {m.group(0)!r}")


if __name__ == "__main__":
    unittest.main()
