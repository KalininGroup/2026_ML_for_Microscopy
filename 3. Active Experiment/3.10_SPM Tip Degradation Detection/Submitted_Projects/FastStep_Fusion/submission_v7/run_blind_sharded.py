# -*- coding: utf-8 -*-
"""Run the official blind_submit.py in parallel shards and merge the CSVs.

blind_submit.py has no --workers flag; it processes the manifest serially (~30-45 s/scan).
This helper splits the manifest entries into K shards, launches the official script
once per shard (subprocess, each with PYTHONPATH pointing at this submission), and
merges the shard CSVs back into the original manifest order.

Usage (from the extracted blind-test package root):
  python <submission>/run_blind_sharded.py \
      --blind-submit code/evaluation/blind_submit.py \
      --detector detector_v7:Detector \
      --manifest data/blind_test/manifest.json --scans data/blind_test \
      --out predictions_v7.csv --tau 0.19943460553660383 --shards 4

The defaults below already target detector_v7 and its calibrated threshold; the command
line flags in the submission e-mail give the same values explicitly.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TAU = "0.19943460553660383"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind-submit", default="code/evaluation/blind_submit.py")
    ap.add_argument("--detector", default="detector_v7:Detector")
    ap.add_argument("--manifest", default="data/blind_test/manifest.json")
    ap.add_argument("--scans", default="data/blind_test")
    ap.add_argument("--out", default="predictions_v7.csv")
    ap.add_argument("--tau", default=TAU)
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--workdir", default="blind_shards")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only first N scans, 1 shard")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.limit > 0:
        entries = entries[: args.limit]
    if not entries:
        raise SystemExit("empty manifest")
    wd = Path(args.workdir); wd.mkdir(parents=True, exist_ok=True)
    k = 1 if args.limit else max(1, min(int(args.shards), len(entries)))
    shards = [entries[i::k] for i in range(k)]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(here) + os.pathsep + env.get("PYTHONPATH", "")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = "1"

    def run(i):
        mf = wd / f"shard_{i}.json"
        mf.write_text(json.dumps(shards[i]), encoding="utf-8")
        out = wd / f"shard_{i}.csv"
        cmd = [args.python, args.blind_submit, "--detector", args.detector,
               "--manifest", str(mf), "--scans", args.scans, "--out", str(out), "--tau", args.tau]
        t0 = time.time()
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(f"[shard {i}] exit={r.returncode} {time.time()-t0:.0f}s: {(r.stdout or '').strip()[-200:]}", flush=True)
        if r.returncode != 0:
            print((r.stderr or "")[-2000:], flush=True)
            raise SystemExit(f"shard {i} failed")
        return out

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=k) as ex:
        outs = list(ex.map(run, range(k)))
    # merge in original manifest order
    by_id = {}
    header = None
    for o in outs:
        with open(o, newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            header = rd.fieldnames if header is None else header
            for row in rd:
                by_id[row["scan_id"]] = row
    rows = [by_id[e["scan_id"]] for e in entries]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader(); w.writerows(rows)
    n_lost = sum(1 for e in entries if e["scan_id"] not in by_id)
    print(f"merged {len(rows)} rows ({n_lost} missing) -> {args.out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
