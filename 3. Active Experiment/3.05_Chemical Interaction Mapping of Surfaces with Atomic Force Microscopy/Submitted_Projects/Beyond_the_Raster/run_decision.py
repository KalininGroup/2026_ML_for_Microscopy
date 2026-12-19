"""Reproduce the regional comparison: python run_decision.py --workers 5."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from afm.decision import acquire
from afm.experiment import protocol
from afm.measure import session
from afm.setup import REAL, RUNS, instrument, save_json, verify


def spec():
    return json.loads((ROOT / "decision_protocol.json").read_text(encoding="utf-8"))


def run_trial(method, seed):
    start = perf_counter()
    p, s = protocol(), spec()
    with session(REAL, p, p["scenarios"][s["scenario"]], seed) as meter:
        decisions = acquire(meter, method, instrument(REAL), p)
    save_json(RUNS / f"decision-{method}-{seed}.json", dict(
        method=method, seed=seed, protocol=p, decision_protocol=s, decisions=decisions,
        readings=[asdict(r) for r in meter.history]))
    return round(perf_counter() - start, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--stage", choices=["acquire", "score", "all"], default="all")
    args = parser.parse_args()
    verify()
    p, s = protocol(), spec()
    prior = json.loads((ROOT / "replication.json").read_text(encoding="utf-8"))
    used = p["development_seeds"] + p["held_out_seeds"] + prior["seeds"]
    if len(set(s["seeds"])) != len(s["seeds"]) or set(used).intersection(s["seeds"]):
        raise ValueError("Noise seeds must be new and unique")
    if args.stage in ("acquire", "all"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(run_trial, m, i): (m, i) for i in s["seeds"] for m in s["methods"]}
            for n, future in enumerate(as_completed(jobs), 1):
                print(f"{n}/{len(jobs)}", *jobs[future], future.result(), "wall s", flush=True)
    if args.stage in ("score", "all"):
        from afm.decision_report import analyse
        analyse(s)


if __name__ == "__main__":
    main()
