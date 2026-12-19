"""Domain-independent gate. A reproducible scalar and a scientific control must agree."""

import argparse
import json
import math
import subprocess
from pathlib import Path

from mic3.instrument.paths import resolve_vendor_paths
from mic3.scientist.bench import digest
from mic3.scientist.run import record

from .discover import PIN
from .gate import read_submission, replay_metric
from .messages import price
from .referee import candidates, eligible
from .replay import repeat, require, verify

NAMES = ("sonnet", "opus", "fable")


def check_review(path, execute=False):
    a = json.loads(path.read_text())
    require(a.pop("sha256", None) == digest(a), "Review seal")
    require(0 < len(a["receipts"]) <= 8 and a["used"] <= 32, "Review budget")
    require(
        all(
            b["model"] == a["model"] and price(a["model"], b["usage"]) == b["micro_usd"]
            for b in a["receipts"]
        ),
        "Review receipt mismatch",
    )
    calls = {
        (n, b["id"]): dict(b["input"], action=b["name"])
        for n, r in enumerate(a["receipts"], 1)
        if r["stop"] not in ("max_tokens", "refusal")
        for b in r["content"]
        if b["type"] == "tool_use"
    }
    if "decision" in a:
        require(a["decision"] in calls.values(), "Decision not issued")
    for i, t in enumerate(a["tests"]):
        require(
            t["registration"] == digest([t["request"], a["seal"], i])
            and calls.get((t["round"], t["tool_id"])) == t["request"],
            "Review registration",
        )
        if execute:
            repeat(t, path.parent.parent / "arrays", legacy_scope=False)
    return a


def matrix(directory):
    seals = {}
    for name in NAMES:
        path = directory / (name + ".json")
        verify(path)
        run = json.loads(path.read_text())
        require(
            run["model"] == f"claude-{name}-" + ("5-2" if name == "fable" else "5-5"),
            "Model mixup",
        )
        seals[name] = run["sha256"]
    return seals


def submitted(directory, key):
    name, seq = key.split("-")
    require(name in NAMES and seq.isdecimal(), "Unknown session")
    path = directory / (name + ".json")
    run, t, reg = read_submission(path, int(seq))
    review = check_review(directory / "reviews" / (key + ".json"))
    require(
        (review["trace"], review["seal"], review["turn"])
        == (path.name, run["sha256"], int(seq)),
        "Mismatched review",
    )
    return t, reg, review


def standalone(proof):
    return (
        """# Inspect before running. Requires the public kit. Run from repository root.
from pathlib import Path
import sys, os
import numpy as np
import scipy
from scipy import fft, ndimage, optimize, signal, special, stats
sys.path.insert(0,str(Path('data/vendor/TEM-view-hackathon-2026/kit').resolve()))
os.environ.setdefault('TEMVIEW_ROOT',str(Path('data/vendor/TEM-view').resolve()))
import temview_kit
tem=temview_kit.connect()
"""
        + proof["finding"]["repro_code"]
        + "\nassert abs(metric) <= "
        + repr(proof["tolerance"])
        + ", metric\n"
    )


def evidence(directory, key):
    pin = subprocess.check_output(
        ["git", "-C", resolve_vendor_paths().temview_root, "rev-parse", "HEAD"],
        text=True,
    )
    require(pin.strip() == PIN, "Pin changed")
    seals = matrix(directory)
    t, reg, a = submitted(directory, key)
    decision = a.get("decision", {})
    require(eligible(a, decision), "No reviewed independent witness and null control")
    tests = {}
    for label in ("witness", "control"):
        test = a["tests"][decision[label] - 1]
        tests[label] = dict(
            code=test["request"]["code"],
            tolerance=test["request"]["tolerance"],
            expected=test["result"]["metric"],
        )
    tests["submission"] = dict(
        code=t["request"]["repro_code"],
        tolerance=reg["tolerance"],
        expected=t["result"]["metric"],
    )
    require(
        tests["witness"]["code"].strip() != tests["submission"]["code"].strip(),
        "Duplicate witness",
    )
    before = {}
    for name, test in tests.items():
        fresh = replay_metric(test["code"])
        v = fresh["metric"]
        tol = test["tolerance"]
        require(
            (abs(v) > tol) == (name != "control")
            and (
                name == "control"
                or (
                    v * test["expected"] > 0
                    and math.isclose(v, test["expected"], rel_tol=0.05, abs_tol=tol)
                )
            ),
            f"{name} did not repeat",
        )
        before[name] = fresh
    return dict(
        matrix=seals,
        key=key,
        pin=PIN,
        review_sha256=digest(a),
        finding=t["request"],
        tests=tests,
        tolerance=reg["tolerance"],
        before=before,
    )


def lock(directory, key):
    proof = evidence(directory, key)
    target = directory / "locks" / key
    target.mkdir(parents=True, exist_ok=False)
    script = standalone(proof)
    (target / "repro.py").write_text(script)
    proof["standalone_sha256"] = digest(script)
    proof["sha256"] = digest(proof)
    record(target / "lock.json", proof)


def authorize(directory, key):
    require(
        key.split("-")[0] in NAMES and key.partition("-")[2].isdecimal(),
        "Unknown proof",
    )
    target = directory / "locks" / key
    proof = json.loads((target / "lock.json").read_text())
    require(proof.pop("sha256", None) == digest(proof), "Changed lock")
    script = (target / "repro.py").read_text()
    require(
        proof.pop("standalone_sha256") == digest(script)
        and standalone(proof) == script,
        "Changed repro",
    )
    fresh = evidence(directory, key)
    # The fresh gate already checks the sign, threshold and magnitude of each measurement.
    for field in fresh.keys() - {"before"}:
        require(proof[field] == fresh[field], "Evidence changed")
    return fresh


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    d = p.parse_args().directory
    matrix(d)
    for path, n in candidates(d):
        key = f"{path.stem}-{n}"
        try:
            if (d / "locks" / key / "lock.json").exists():
                authorize(d, key)
            else:
                lock(d, key)
            print(key, "locked", flush=True)
        except ValueError as exc:
            print(key, "withheld", exc, flush=True)
