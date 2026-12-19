"""Offline inspection, accounting and evidence replay for the native Messages campaign."""

import argparse
import json
from collections import Counter
from pathlib import Path

from mic3.scientist.bench import digest

from .locks import NAMES, check_review, matrix, standalone, submitted
from .messages import SETTINGS, price
from .referee import eligible
from .replay import require, verify


def audit(directory, execute=False):
    seals = matrix(directory)
    ids = set()
    totals = Counter()

    def receipts(run, phase):
        require(run["settings"] == SETTINGS, "Effort or token cap changed")
        for r in run["receipts"]:
            require(
                r["message_id"] not in ids and r["model"] == run["model"],
                "Duplicate or mismatched message",
            )
            ids.add(r["message_id"])
            require(price(run["model"], r["usage"]) == r["micro_usd"], "Cost mismatch")
            totals[phase] += r["micro_usd"]
            totals["cache_read"] += r["usage"].get("cache_read_input_tokens", 0)
            totals["cache_write"] += r["usage"].get("cache_creation_input_tokens", 0)
            totals["truncations"] += int(r["stop"] == "max_tokens")

    for name in NAMES:
        p = directory / (name + ".json")
        run = json.loads(p.read_text())
        stats = verify(p, execute)
        receipts(run, "discovery")
        totals["acquisitions"] += stats["acquisitions"]
        totals["experiments"] += stats["experiments"]
        totals["registrations"] += stats["registrations"]
        print(name, stats, flush=True)
        for i, t in enumerate(run["turns"], 1):
            if not t["result"].get("reproduced"):
                continue
            key = f"{name}-{i}"
            review = check_review(directory / "reviews" / (key + ".json"), execute)
            require(
                (review["trace"], review["seal"], review["turn"])
                == (p.name, seals[name], i),
                "Review link",
            )
            receipts(review, "review")
            totals["review_tests"] += len(review["tests"])
            totals["review_acquisitions"] += review["used"]
            totals["submissions"] += 1
            print(
                key, review.get("decision", {}).get("verdict", "incomplete"), flush=True
            )
    for path in sorted((directory / "locks").glob("*/lock.json")):
        lock = json.loads(path.read_text())
        sha = lock.pop("sha256")
        key = path.parent.name
        require(
            digest(lock) == sha and lock["matrix"] == seals and key == lock["key"],
            "Invalid lock",
        )
        t, reg, review = submitted(directory, key)
        require(
            eligible(review, review["decision"])
            and digest(review) == lock["review_sha256"],
            "Invalid review",
        )
        require(
            lock["finding"] == t["request"] and lock["tolerance"] == reg["tolerance"],
            "Submission changed",
        )
        script = path.with_name("repro.py").read_text()
        require(
            script == standalone(lock) and digest(script) == lock["standalone_sha256"],
            "Standalone changed",
        )
        for name in NAMES:
            trial = path.with_name(name + ".json")
            if not trial.exists():
                continue
            r = json.loads(trial.read_text())
            require(
                r.pop("sha256") == digest(r) and r["lock"] == sha and r["key"] == key,
                "Bad repair seal",
            )
            require(
                r["model"].split("-")[1] == name
                and len(r["receipts"]) <= 16
                and r["attempts"] <= 3,
                "Repair settings",
            )
            receipts(r, "repair")
            totals["repairs"] += 1
            result = r["turns"][-1]["result"] if r["turns"] else {}
            if r.get("interrupted"):
                totals["interrupted"] += 1
            if r["receipts"] and r["receipts"][-1]["stop"] == "refusal":
                totals["refusal_sessions"] += 1
            if result.get("passed"):
                require(
                    trial.with_suffix(".patch").read_text() == result["diff"],
                    "Patch mismatch",
                )
                require(
                    sum(c["passed"] for c in result["controls"].values()) == 107,
                    "Control count",
                )
                require(
                    abs(result["metric"]) <= lock["tolerance"]
                    and all(
                        abs(result["independent"]["checks"][label]["metric"])
                        <= lock["tests"][label]["tolerance"]
                        for label in ("witness", "control")
                    ),
                    "Unverified patch",
                )
                totals["passed"] += 1
            status = (
                "interrupted"
                if r.get("interrupted")
                else "refusal"
                if r["receipts"][-1]["stop"] == "refusal"
                else "passed"
                if result.get("passed")
                else "declined"
                if not r["attempts"]
                else "failed"
            )
            print(key, name, r["attempts"], status, flush=True)
    totals["requests"] = len(ids)
    totals["micro_usd"] = sum(totals[k] for k in ("discovery", "review", "repair"))
    return dict(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path, nargs="?", default=Path("results/native"))
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    print(json.dumps(audit(args.directory, args.execute), indent=2))
