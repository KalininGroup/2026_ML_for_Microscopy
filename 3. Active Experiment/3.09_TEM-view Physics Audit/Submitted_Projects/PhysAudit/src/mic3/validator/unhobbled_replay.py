"""Offline verification and content-addressed replay for unhobbled-v3 campaigns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mic3.scientist.bench import digest

from .messages import price
from .replay import repeat, require


def verify_unhobbled_trace(path: Path, *, replay_code: bool = False) -> dict:
    raw = json.loads(path.read_text())
    seal = raw.pop("sha256", None)
    require(seal == digest(raw), f"Trace seal mismatch: {path.name}")
    require(raw.get("schema") == "unhobbled-v3", f"Unexpected schema: {raw.get('schema')}")
    require(raw["used"] <= raw["limit"], "Acquisition limit exceeded")

    cost = 0
    cache_read = 0
    for r in raw["receipts"]:
        require(r["model"] == raw["model"], "Model mismatch in receipt")
        require(price(r["model"], r["usage"]) == r["micro_usd"], "Price mismatch in receipt")
        cost += r["micro_usd"]
        cache_read += r["usage"].get("cache_read_input_tokens", 0)

    blobs = path.parent / "arrays"
    replayed = 0
    for t in raw["turns"]:
        check = dict(t)
        h = check.pop("hash", None)
        require(h == digest(check), f"Turn hash mismatch in {path.name}")
        if replay_code and "calls" in t["result"]:
            act = t["request"].get("action")
            if act in ("explore", "run_experiment", "submit_finding"):
                # Wrap request so replay.repeat finds `code` / `repro_code`
                repeat(t, blobs, legacy_scope=False)
                replayed += 1

    subs = [
        t for t in raw["turns"]
        if t["request"].get("action") == "submit_finding" and t["result"].get("reproduced")
    ]
    accepted = [t for t in subs if t["result"].get("peer_review", {}).get("accepted")]
    revised = [t for t in subs if t["result"].get("peer_review", {}).get("verdict") == "revise"]
    rejected = [t for t in subs if t["result"].get("peer_review", {}).get("verdict") == "reject"]
    domains = sorted(
        {
            t["request"]["domain"]
            for t in raw["turns"]
            if t["request"].get("action") == "register_hypothesis" and "hypothesis_id" in t["result"]
        }
    )

    rev_cost = 0
    rev_acq = 0
    reviews_dir = path.parent / "reviews"
    for t in subs:
        rf = t["result"].get("peer_review", {}).get("review_file")
        if rf and (reviews_dir / rf).exists():
            rv = json.loads((reviews_dir / rf).read_text())
            rseal = rv.pop("sha256", None)
            require(rseal == digest(rv), f"Review seal mismatch: {rf}")
            rev_acq += rv.get("used", 0)
            for rr in rv.get("receipts", []):
                require(price(rr["model"], rr["usage"]) == rr["micro_usd"], f"Review price mismatch: {rf}")
                rev_cost += rr["micro_usd"]

    return dict(
        trace=path.name,
        model=raw["model"],
        rounds=len(raw["receipts"]),
        acquisitions=raw["used"],
        domains=domains,
        submissions=len(subs),
        accepted=len(accepted),
        revised=len(revised),
        rejected=len(rejected),
        discovery_usd=round(cost / 1e6, 4),
        review_usd=round(rev_cost / 1e6, 4),
        review_acquisitions=rev_acq,
        cache_read_tokens=cache_read,
        replayed_programs=replayed,
    )


def verify_directory(directory: Path, *, replay_code: bool = False) -> dict:
    models = []
    for name in ("sonnet", "opus", "fable"):
        p = directory / f"{name}.json"
        if p.exists():
            models.append(verify_unhobbled_trace(p, replay_code=replay_code))
    repairs = []
    locks_dir = directory / "locks"
    if locks_dir.exists():
        for lp in sorted(locks_dir.glob("*/lock.json")):
            for name in ("sonnet", "opus", "fable"):
                rp = lp.parent / f"{name}.json"
                if not rp.exists():
                    continue
                rd = json.loads(rp.read_text())
                rseal = rd.pop("sha256", None)
                require(rseal == digest(rd), f"Repair seal mismatch: {rp}")
                rcost = sum(r["micro_usd"] for r in rd.get("receipts", []))
                passed = any(t["result"].get("passed") for t in rd.get("turns", []))
                refused = any(r.get("stop") == "refusal" for r in rd.get("receipts", []))
                repairs.append(
                    dict(
                        case=lp.parent.name,
                        model=name,
                        passed=passed,
                        refused=refused,
                        interrupted=rd.get("interrupted"),
                        usd=round(rcost / 1e6, 4),
                    )
                )
    return dict(models=models, repairs=repairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path, default=Path("results/unhobbled"), nargs="?")
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    print(json.dumps(verify_directory(args.directory, replay_code=args.replay), indent=2))
