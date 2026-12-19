"""Lead-only, read-only audit of the original four handoffs. Run at the repository root."""
import base64
import csv
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

BASE = "fa18a9f236b0fe132e334d579085e25d02b9063a"
TIPS = dict(a1="1eeaeaf0e4696117ec5d44fc5f18ed69d543c24e",
            a2="1847c1a9a0d53dcb6cf66df061f0d0c4a2e4520e",
            a3="f8217f5b9725328266f46154ab7290c12da611a2",
            a4="f33f2056449c3edaca08fb9f19e3908bcc5ca95c")
ORDER = dict(a1="nominal affine shrink offset scale extension",
             a2="window5 uniform5 proportional5 vote5 window2 window3 window86 profile5",
             a3="core absolute energy geometry no_pin asym alternative",
             a4="direct augmented joint regression representation repeat")
FINAL = ["a1/extension", "a2/window2", "a3/core", "a4/direct"]
LEVELS = ("easy", "medium", "hard")
CONTROL = "baseline/official"
INPUTS = "569d37a653917bd676c31f2b5f4895a5279fcad6bc567e3b4935370b19f44286"
LOCK = "49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9"
STARTER = "8939a6f1ddae4e637b2b1c8d1a9452294f72674d"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], text=True).strip()


def check_starter():
    dist = metadata.distribution("cascade-hunters")
    assert json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"] == STARTER
    for name, digest, size in csv.reader(dist.read_text("RECORD").splitlines()):
        if name.startswith("cascade_hunters/") and name.endswith(".py"):
            data = dist.locate_file(name).read_bytes()
            h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            assert len(data) == int(size) and digest == "sha256=" + h
    assert sha(Path("uv.lock")) == LOCK
    print(sys.version, np.__version__, metadata.version("scipy"), STARTER)


def inspect(a, tip):
    d = Path("../cascade-agents") / a
    n, c = d / "notes" / a, d / "results/curated" / a
    assert git("-C", d, "rev-parse", "HEAD") == git("rev-parse", "agent/" + a) == tip
    assert git("-C", d, "branch", "--show-current") == "agent/" + a
    assert not git("-C", d, "status", "--porcelain")
    assert git("merge-base", BASE, tip) == BASE
    roots = tuple(r + "/" + a + "/" for r in ("approaches", "notes", "configs", "results/curated", "figures/curated"))
    history = git("log", "--format=", "--name-only", BASE + ".." + tip).splitlines()
    assert all(p.startswith(roots) for p in history if p)
    goal = d / "GOAL.md"
    assert goal.is_file() and not goal.is_symlink() and goal.stat().st_size
    assert goal.read_bytes() == (n / "GOAL.md").read_bytes()
    assert git("rev-list", "--count", BASE + ".." + tip, "--", f"notes/{a}/GOAL.md") == "1"
    print(a, tip, "goal", sha(goal))
    for line in git("ls-tree", "-rl", tip, "--", *roots).splitlines():
        mode, _, _, size, path = line.split(maxsplit=4)
        assert mode == "100644" and int(size) < 2**20
        assert Path(path).suffix in {".json", ".md", ".py", ".svg", ".png", ".pdf"}
        if path.endswith(".json"):
            value = read(d / path)
            assert not any(k in value for k in ("key", "predictions", "answers", "near_flags"))
    expected = [CONTROL] + [a + "/" + v for v in ORDER[a].split()]
    paths = sorted((d / "runs").iterdir())
    assert len(paths) == len(expected)
    rows = {}
    for folder, spec in zip(paths, expected, strict=True):
        plan, rec = (read(folder / (p + ".json")) for p in ("plan", "record"))
        assert all(rec[k] == val for k, val in plan.items() if k != "outputs")
        assert rec["id"] == folder.name and rec["target"] == spec
        assert (n / (folder.name + ".md")).read_text().strip()
        assert rec["status"] == "complete" and rec["split"] == "tune"
        assert rec["dataset"] == os.environ["CASCADE_REVISION"]
        assert rec["python"] == "3.12.3 (main, Aug 31 2026, 10:18:26) [GCC 13.3.0]"
        assert sys.version_info[:3] == (3, 12, 3) and sys.version.endswith("[GCC 13.3.0]")
        assert rec["lock_sha256"] == LOCK and rec["protocol"] == "cascade-v1" and rec["inputs_sha256"] == INPUTS
        rev = rec["revision"]
        assert git("merge-base", tip, rev) == rev
        assert not git("diff", "--name-only", BASE, rev, "--", "src", "evaluation", "uv.lock", "configs/baseline")
        fn = "configs/" + spec + ".json"
        cfg = read(d / fn)
        assert json.loads(git("show", rev + ":" + fn)) == cfg
        assert rec["configs"] == {spec: cfg} and list(rec["outputs"]) == [spec]
        assert cfg["seed"] == (0 if spec == CONTROL else 73 if spec == "a4/repeat" else 31)
        if spec != CONTROL:
            assert not git("diff", "--name-only", "--diff-filter=MD", rev, tip, "--", f"approaches/{a}")
        out = rec["outputs"][spec]
        assert out["csv"] == spec.replace("/", ".") + ".csv" and sha(folder / out["csv"]) == out["sha256"]
        m = out["metrics"]
        if a == "a1":
            r = read(c / "tuning.json")["rows"][spec.split("/")[1]]
            assert r["id"] == folder.name and r["record_sha256"] == sha(folder / "record.json")
            assert r["plan_sha256"] == sha(folder / "plan.json") and r["prediction_sha256"] == out["sha256"]
            assert r["metrics"]["overall"] == m["overall"]
            assert all(m[l].items() <= r["metrics"][l].items() for l in LEVELS)
        else:
            export = read(next(c.rglob(folder.name + ".json")))
            assert all(rec[k] == export[k] for k in rec if k not in ("interpretation", "limitations"))
        assert all(m[l]["n"] == 20 and not m[l]["missing"] for l in LEVELS)
        ticks = sum(w * round(m[l]["near"] * 20) for w, l in enumerate(LEVELS, 1))
        assert abs(m["overall"] - ticks / 120) < 1e-14
        exact = sum(round(m[l]["exact"] * 20) for l in LEVELS)
        rows[spec] = (ticks, exact, m["hard"]["near"], out["seconds"])
        print(spec, rev[:8], ticks, exact, out["sha256"][:10])
    if a == "a1":
        for k, ref in read(c / "sources.json").items():
            assert sha(c / (k + ".json")) == ref["sha256"] == sha(d / "scratch/a1" / ref["run"] / ref["local"])
        dev, diag = [read(c / (k + ".json"))["rows"] for k in ("development", "diagnostic")]
        for group, alias in [(("reg1", "reg2", "reg3"), "shrink"), (("curve", "tip", "bias", "joint"), "extension")]:
            def rank(v):
                p = read(d / f"configs/a1/{v}.json")["params"]
                return (-dev[v]["metrics"]["overall"], -dev[v]["exact"], p["penalty"]) if alias == "shrink" else (
                    -dev[v]["metrics"]["overall"], len(p["free"]), read(c / "pilot.json")["timing"][v]["total"], v)
            src = min(group, key=rank)
            assert sha(d / f"configs/a1/{src}.json") == sha(d / f"configs/a1/{alias}.json")
        good = []
        for s in expected[2:]:
            v = {"a1/shrink": "reg2", "a1/extension": "curve"}.get(s, s.split("/")[1])
            def diff(ref, profiles):
                return sum(diag[v]["profiles"][p]["near"] - diag[ref]["profiles"][p]["near"] for p in profiles)
            if (diff("official", ["noisy-tip", "warm-broad"]) >= -1 and diff("nominal", ["miscalibrated", "mixed"]) > 0
                    and rows[s][0] > max(rows[CONTROL][0], rows["a1/nominal"][0])):
                good.append(s)
        winner = min(good, key=lambda s: (-rows[s][0], -rows[s][1], len(read(d / f"configs/{s}.json")["params"]["free"]), rows[s][3], s))
    if a == "a2":
        fit = read(d / "artifacts/a2/fit_summary.json")
        assert sha(d / "artifacts/a2/fit_summary.json") == "8e1d96943a4261a87341c8f497fa8fa52be89f3cd4a4fccb634f90e78e62d2a7"
        assert fit["n_cases"] == 480 and not fit["parity_mismatches"]
        winner = max(expected[1:], key=lambda s: rows[s][:3])
        assert read(d / f"configs/{winner}.json")["params"]["beta"] == fit["fits"]["linear_uniform"]["beta"]
    if a == "a3":
        winner = max(["a3/core", "a3/alternative"], key=lambda s: rows[s][0])
        fit = read(c / "fit_v3.json")
        assert fit["index_range"] == [0, 1032]
        for s in expected[1:]:
            cfg = read(d / f"configs/{s}.json")
            assert sha(c / "fit_v3.json") in cfg["plan"]
            for k in ("bias", "scale"):
                for feat, val in cfg["params"][k].items():
                    assert round(fit["features"][feat][k], 6) == val
    if a == "a4":
        lc = read(c / "learning_curve.json")
        assert lc["n_locked"] == 4128 and max(p["consecutive_small_gains_after_full_coverage"] for p in lc["curve"]) < 2
        fit = read(next((d / "scratch/a4/records").glob("2d1c*_record.json")))
        for s in expected[1:]:
            v = fit["variants"][s.split("/")[1]]
            art = v["artifact"]
            path = d / "artifacts/a4" / art["file"]
            assert path.resolve() == Path(os.path.abspath(path)) and not path.is_symlink()
            assert sha(path) == art["sha256"] and read(d / f"configs/{s}.json")["files"] == {path.name: sha(path)}
            with np.load(path, allow_pickle=False) as weights:
                assert all(np.isfinite(weights[k]).all() for k in weights.files)
                assert (weights["sd_x"] > 0).all() and weights["vocab"].shape == (86, 3)
                if s == "a4/direct":
                    assert lc["direct_artifact"] == art and weights["proj"].shape == (1476, 112)
                    assert weights["Wy"].shape == (64, 86) and not weights["has_aux"].item()
            print(s, v["opt_info"])
        winner = max(expected[1:5], key=lambda s: (rows[s][0], rows[s][2]))
    assert rows[winner][0] > rows[CONTROL][0]
    return winner


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    check_starter()
    assert [inspect(a, tip) for a, tip in TIPS.items()] == FINAL
    print("Verified all original nominations")
