"""Post-primary matched-budget dose study: python run_balance.py --workers 5."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json

import run_decision  # paths and single-threaded BLAS before numerical imports

from afm.decision import acquire
from afm.experiment import protocol
from afm.measure import session
from afm.setup import REAL, ROOT, RUNS, instrument, save_json, verify


def spec():
    return json.loads((ROOT / "balance_protocol.json").read_text(encoding="utf-8"))


def run_trial(slots, seed):
    p, s = protocol(), spec()
    with session(REAL, p, p["scenarios"][s["scenario"]], seed) as meter:
        decisions = acquire(meter, "active", instrument(REAL), p, slots=slots)
    save_json(RUNS / f"balance-{slots}-{seed}.json", dict(
        slots=slots, seed=seed, protocol=p, balance_protocol=s, decisions=decisions,
        readings=[asdict(r) for r in meter.history]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--stage", choices=["acquire", "score", "all"], default="all")
    args = parser.parse_args()
    verify()
    p, s = protocol(), spec()
    prior = json.loads((ROOT / "replication.json").read_text(encoding="utf-8"))
    used = p["development_seeds"] + p["held_out_seeds"] + prior["seeds"] + run_decision.spec()["seeds"]
    if len(set(s["seeds"])) != len(s["seeds"]) or set(used).intersection(s["seeds"]):
        raise ValueError("Noise seeds must be new and unique")
    if args.stage in ("acquire", "all"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(run_trial, k, i): (k, i) for i in s["seeds"] for k in s["slots"]}
            for n, future in enumerate(as_completed(jobs), 1):
                future.result()
                print(f"{n}/{len(jobs)} slots, seed:", *jobs[future], flush=True)
    if args.stage in ("score", "all"):
        from afm.balance_report import analyse
        analyse(s)


if __name__ == "__main__":
    main()
