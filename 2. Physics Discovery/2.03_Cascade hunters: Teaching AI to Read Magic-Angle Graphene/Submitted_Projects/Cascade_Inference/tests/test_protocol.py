"""Offline checks. Dummy approaches and their results live only in temp repos."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cascade_hunters.score import score
import numpy as np

from evaluation.check import REV, verify
from evaluation.protocol import BASE, FULL, cases, evaluate, pack, validate, write_csv
from evaluation.run import plan
from src.synthetic import FIELDS, _rng, training

ROW = dict(theta=1.04, eps=6, w0w1=0.8)


class Protocol(unittest.TestCase):
    def test_official(self):
        ids = ["b", "c", "a"]
        answers = {i: dict(ROW, level=l) for i, l in zip(ids, ("easy", "medium", "hard"))}
        rows = [ROW, dict(ROW, theta=1.0605, eps=7.00005), dict(ROW, w0w1=0.9)]
        rows = [dict(r, theta_sigma=0.02, eps_sigma=1, w0w1_sigma=0) for r in rows]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pred.csv"
            write_csv(path, rows, ids)
            result = evaluate(path, answers, 1)
            self.assertEqual(result, score(dict(zip(ids, rows)), answers))
            self.assertEqual(result["overall"], 0.5)
            self.assertEqual(result["hard"]["coverage_2sigma"], 1)
            with self.assertRaises(ValueError):
                evaluate(path, dict(answers, extra=answers["a"]), 1)
            path.write_text(path.read_text().replace("b,", "a,"))
            with self.assertRaises(ValueError):
                evaluate(path, answers, 1)

    def test_validation(self):
        full = dict(ROW, theta_sigma=0, eps_sigma=0.1, w0w1_sigma=0.1)
        self.assertEqual(validate([full], ["a"]), FULL)
        self.assertEqual(validate([dict(ROW, eps=5.234)], ["a"]), BASE)
        bad = [dict(ROW, theta=t) for t in (None, True, "1", np.nan, np.inf)]
        bad += [{}, dict(ROW, id="a"), dict(ROW, theta_sigma=0), dict(full, eps_sigma=-1)]
        for row in bad:
            with self.subTest(row=row), self.assertRaises(ValueError):
                validate([row], ["a"])
        for rows, ids in [([full, ROW], ["a", "b"]), ([ROW, ROW], ["a", "a"]),
                          ([ROW], []), ([], ["a"]), ([], [])]:
            with self.assertRaises(ValueError):
                validate(rows, ids)

    def test_partitions(self):
        verify("theory")
        for stream in ("balance", "measurement", "target"):
            draws = {_rng(split, i, stream, key).bytes(16)
                     for split, key in [("train", ""), ("tune", ""),
                                        ("holdout", "fixture1"), ("holdout", "fixture2")]
                     for i in range(240)}
            self.assertEqual(len(draws), 960)
        with self.assertRaises(ValueError):
            _rng("holdout", 0, "target", "")
        a, b = training(0), training(0)
        self.assertEqual(set(a[0]), set(FIELDS))
        self.assertEqual(a[1], b[1])
        for field in FIELDS:
            np.testing.assert_array_equal(a[0][field], b[0][field])
        _, tune, _ = next(cases("tune"))
        self.assertFalse(np.array_equal(tune["didv"], a[0]["didv"]))
        _, payload, _ = pack({"private_id": dict(tune, truth="sentinel", meta="sentinel")})
        self.assertNotIn(b"private_id", payload)
        self.assertNotIn(b"sentinel", payload)
        with self.assertRaises(KeyError):
            next(cases("test"))

    def test_lead_gate(self):
        with patch("evaluation.run.git", return_value="agent/lab"):
            for split in ("holdout", "dev"):
                with self.assertRaises(PermissionError):
                    plan(split, "fixture")
        with patch("evaluation.run.git", return_value="main"), \
                patch("evaluation.run.Path.is_dir", return_value=True), \
                patch("evaluation.run.tracked", return_value={"frozen": False, "candidates": []}):
            with self.assertRaises(ValueError):
                plan("holdout", "fixture")


DUMMY = '''
import os
from pathlib import Path
import cascade_hunters as ch

def build(config, seed, files):
    assert set(os.environ) >= {"CASCADE_HUNTERS_DATA"}
    assert "SECRET_PROBE" not in os.environ
    assert config == {"dummy": True} and seed == 31 and not files
    assert len(ch.theory_index()) == 86
    def denied(op):
        try:
            op()
        except PermissionError:
            return
        raise AssertionError("leak")
    denied(ch.dev_answers)
    denied(lambda: list((ch.data_dir() / "pseudo/dev").iterdir()))
    denied(lambda: (ch.data_dir() / "private").read_bytes())
    denied(lambda: (ch.data_dir() / "write_probe").write_text("test"))
    denied(lambda: (Path.cwd() / "write_probe").write_text("test"))
    def predict(sample):
        assert set(sample) == {"bias", "gate", "didv", "current"}
        assert not sample["didv"].flags.writeable
        return dict(theta=1.02, eps=7, w0w1=0.7)
    return predict
'''


class Integration(unittest.TestCase):
    def test_parallel_dummy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for d in ("evaluation", "src"):
                shutil.copytree(d, root / d, ignore=shutil.ignore_patterns("__pycache__"))
            for f in ("uv.lock", "pyproject.toml", ".python-version", ".gitignore"):
                shutil.copy(f, root)
            (root / ".venv").symlink_to(Path.cwd() / ".venv")
            data = root / "data" / REV
            (data / "pseudo/dev").mkdir(parents=True)
            (data / "pseudo/dev/answers.csv").write_text("id,level\n")
            (data / "private").write_text("secret")
            (data / "theory").symlink_to(verify("theory") / "theory")
            (root / "approaches/dummy").mkdir(parents=True)
            (root / "approaches/dummy/method.py").write_text(DUMMY)
            (root / "configs/dummy").mkdir(parents=True)
            (root / "configs/dummy/check.json").write_text(json.dumps(
                dict(seed=31, plan="Temporary test", params={"dummy": True})))
            for args in [["init", "-q", "-b", "agent/lab"], ["add", "."],
                         ["-c", "user.name=Fixture", "-c", "user.email=test@example.org",
                          "commit", "-qm", "Fixture"]]:
                subprocess.run(["git", *args], cwd=root, check=True)

            def launch(_):
                env = dict(os.environ, CASCADE_HUNTERS_DATA=str(data), SECRET_PROBE="secret",
                           UV_CACHE_DIR=str(root / ".cache/uv"))
                subprocess.run([".venv/bin/python", "-m", "evaluation.run", "tune", "dummy/check"],
                               cwd=root, env=env, check=True, stdout=subprocess.DEVNULL)

            with ThreadPoolExecutor(2) as pool:
                list(pool.map(launch, range(2)))
            records = [json.loads(p.read_text()) for p in (root / "runs").glob("*/record.json")]
            self.assertEqual(len({r["id"] for r in records}), 2)
            self.assertEqual(len({r["inputs_sha256"] for r in records}), 1)
            a, b = [r["outputs"]["dummy/check"] for r in records]
            self.assertEqual(a["sha256"], b["sha256"])
            self.assertEqual(a["metrics"], b["metrics"])
            for level in ("easy", "medium", "hard"):
                self.assertEqual(a["metrics"][level]["n"], 20)


if __name__ == "__main__":
    unittest.main()
