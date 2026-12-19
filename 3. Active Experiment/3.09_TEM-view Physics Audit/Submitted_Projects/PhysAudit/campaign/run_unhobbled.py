"""Orchestrator for the Unhobbled Peer-Reviewed AI Scientist campaign (v3).

Usage:
  # 1. Smoke-test Opus repair on one existing lock (verify 0 refusals before full campaign)
  .venv/bin/python campaign/run_unhobbled.py --paid --smoke-repair

  # 2. Run unhobbled discovery + live peer review for one or more models
  .venv/bin/python campaign/run_unhobbled.py --paid --directory results/unhobbled --models claude-sonnet-5-5

  # 3. Build locks from accepted peer-reviewed findings and run Phase 2 repair matrix
  .venv/bin/python campaign/run_unhobbled.py --paid --directory results/unhobbled --lock-and-repair
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from mic3.scientist import api
from mic3.validator.peer_review import UNHOBBLED_LEDGER, UNHOBBLED_LIMIT
from mic3.validator.unhobbled import investigate
from mic3.validator.unhobbled_repair import build_lock, repair_lock


def _setup_env():
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _spend_usd(ledger: Path = UNHOBBLED_LEDGER) -> float:
    if not ledger.exists():
        return 0.0
    return sum(json.loads(ledger.read_text()).values()) / 1e6


def summarize_discovery(directory: Path) -> list[dict]:
    rows = []
    for name in ("sonnet", "opus", "fable"):
        p = directory / f"{name}.json"
        if not p.exists():
            continue
        run = json.loads(p.read_text())
        subs = [
            (i + 1, t)
            for i, t in enumerate(run["turns"])
            if t["request"].get("action") == "submit_finding" and t["result"].get("reproduced")
        ]
        accepted = [(i, t) for i, t in subs if t["result"].get("peer_review", {}).get("accepted")]
        revised = [(i, t) for i, t in subs if t["result"].get("peer_review", {}).get("verdict") == "revise"]
        rejected = [(i, t) for i, t in subs if t["result"].get("peer_review", {}).get("verdict") == "reject"]
        disc_usd = sum(r["micro_usd"] for r in run["receipts"]) / 1e6
        rev_usd = 0.0
        for _, t in subs:
            rf = t["result"].get("peer_review", {}).get("review_file")
            if rf and (directory / "reviews" / rf).exists():
                rv = json.loads((directory / "reviews" / rf).read_text())
                rev_usd += sum(r["micro_usd"] for r in rv.get("receipts", [])) / 1e6
        doms = sorted(
            {
                t["request"]["domain"]
                for t in run["turns"]
                if t["request"].get("action") == "register_hypothesis" and "hypothesis_id" in t["result"]
            }
        )
        rows.append(
            dict(
                model=name,
                rounds=len(run["receipts"]),
                acquisitions=run["used"],
                domains=doms,
                submissions=len(subs),
                accepted=len(accepted),
                revised=len(revised),
                rejected=len(rejected),
                accepted_titles=[f"{name}-{i}: {t['request']['title']}" for i, t in accepted],
                discovery_usd=round(disc_usd, 4),
                review_usd=round(rev_usd, 4),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--paid", action="store_true", required=True)
    p.add_argument("--directory", type=Path, default=Path("results/unhobbled"))
    p.add_argument("--models", nargs="+", choices=api.RATES, default=[])
    p.add_argument("--acquisitions", type=int, default=300)
    p.add_argument("--rounds", type=int, default=75)
    p.add_argument("--smoke-repair", action="store_true")
    p.add_argument("--lock-only", action="store_true")
    p.add_argument("--repair-cases", nargs="+", default=[])
    p.add_argument("--repair-models", nargs="+", choices=api.RATES, default=list(api.RATES))
    args = p.parse_args()

    _setup_env()
    api.key()

    if args.smoke_repair:
        lock = Path("results/native/locks/sonnet-37/lock.json")
        out = Path("runs/smoke-opus-repair.json")
        if out.exists():
            out.unlink()
        if out.with_suffix(".patch").exists():
            out.with_suffix(".patch").unlink()
        print(f"[smoke] Testing clean Opus repair prompt on {lock}...", flush=True)
        res = repair_lock(lock, "claude-opus-5-5", out_path=out)
        stops = [r.get("stop") for r in res["receipts"]]
        passed = any(t["result"].get("passed") for t in res["turns"])
        print(f"[smoke] stops={stops} passed={passed} spend=${_spend_usd():.4f}", flush=True)
        return

    if args.models:
        api.key("VALENCY_TOKEN")
        args.directory.mkdir(parents=True, exist_ok=True)
        for model in args.models:
            stem = model.split("-")[1]
            out = args.directory / f"{stem}.json"
            if out.exists():
                print(f"[skip] {out} already exists", flush=True)
                continue
            print(f"[discover] Starting {model} -> {out} (spend so far ${_spend_usd():.2f}/${UNHOBBLED_LIMIT/1e6:.0f})", flush=True)
            investigate(out, model, acq_limit=args.acquisitions, rounds=args.rounds)
            print(f"[discover] Done {model} (spend so far ${_spend_usd():.2f})", flush=True)

        summary = summarize_discovery(args.directory)
        print(json.dumps(summary, indent=2), flush=True)

    if args.lock_only:
        for name in ("sonnet", "opus", "fable"):
            tp = args.directory / f"{name}.json"
            if not tp.exists():
                continue
            run = json.loads(tp.read_text())
            for i, t in enumerate(run["turns"], 1):
                if (
                    t["request"].get("action") == "submit_finding"
                    and t["result"].get("peer_review", {}).get("accepted")
                ):
                    key = f"{name}-{i}"
                    lp = args.directory / "locks" / key / "lock.json"
                    if lp.exists():
                        print(f"[lock] exists: {key}")
                        continue
                    try:
                        built = build_lock(args.directory, name, i)
                        print(f"[lock] built: {built}", flush=True)
                    except Exception as exc:
                        print(f"[lock] FAILED {key}: {exc}", flush=True)

    if args.repair_cases:
        for key in args.repair_cases:
            lock = args.directory / "locks" / key / "lock.json"
            if not lock.exists():
                raise FileNotFoundError(f"Missing lock: {lock}")
            for model in args.repair_models:
                stem = model.split("-")[1]
                target = lock.parent / f"{stem}.json"
                if target.exists():
                    print(f"[repair] skip existing {target}")
                    continue
                print(f"[repair] {key} x {model} (spend ${_spend_usd():.2f}/${UNHOBBLED_LIMIT/1e6:.0f})", flush=True)
                res = repair_lock(lock, model)
                stops = [r.get("stop") for r in res["receipts"]]
                if "refusal" in stops:
                    print(f"[CIRCUIT BREAKER] Refusal on {key} x {model}; stopping batch.", flush=True)
                    return


if __name__ == "__main__":
    main()
