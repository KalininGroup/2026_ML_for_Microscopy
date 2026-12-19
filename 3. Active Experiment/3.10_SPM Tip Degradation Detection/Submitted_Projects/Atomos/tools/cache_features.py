"""Compute the tip-camera features for every line of every cached scan, once.

Reads cache/rows/<scan_id>.npz (made by tools/dump_rows.py), runs
team.features.line_features on each line, and writes
cache/features_train.npz and cache/features_val.npz with:
  X             (scans, lines, features) float64, nan = "no information"
  names         FEATURE_NAMES, so columns never get mixed up
  scan_id, cls, y0, pitch, first_obs   one per scan (y0 = -1 for clean)
  features_hash fingerprint of code/team/features.py (detects a stale cache)

Re-run whenever code/team/features.py changes.

Usage (PowerShell, from the challenge folder):
  .\\setup_env.cmd python tools\\cache_features.py            # all 200 scans, 4 workers
  .\\setup_env.cmd python tools\\cache_features.py --workers 2
"""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from team.features import FEATURE_NAMES, line_features   # noqa: E402

CACHE = ROOT / "cache"
FEATURES_FILE = ROOT / "code" / "team" / "features.py"


def features_hash():
    return hashlib.sha256(FEATURES_FILE.read_bytes()).hexdigest()[:16]


def one_scan(scan_id):
    """All lines of one scan -> (scan_id, array of shape (lines, features))."""
    with np.load(CACHE / "rows" / f"{scan_id}.npz") as d:
        trace, retrace, pitch = d["trace"], d["retrace"], float(d["pixel_size_nm"])
    out = np.empty((trace.shape[0], len(FEATURE_NAMES)))
    for y in range(trace.shape[0]):
        out[y] = line_features(trace[y], retrace[y], pitch)
    return scan_id, out


def is_stale(split):
    """True if the saved feature cache was built from a different features.py."""
    path = CACHE / f"features_{split}.npz"
    if not path.exists():
        return True
    with np.load(path) as d:
        return str(d["features_hash"]) != features_hash()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    index = json.loads((CACHE / "rows" / "index.json").read_text())
    ids = [e["scan_id"] for e in index]
    start, results = time.time(), {}
    pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    stream = pool.map(one_scan, ids, chunksize=2) if pool else map(one_scan, ids)
    for n, (scan_id, feats) in enumerate(stream, 1):
        results[scan_id] = feats
        if n % 10 == 0 or n == len(ids):
            rate = (time.time() - start) / n
            print(f"{n:3d}/{len(ids)} scans  ({rate:.1f} s per scan, "
                  f"~{rate * (len(ids) - n) / 60:.1f} min left)", flush=True)
    if pool:
        pool.shutdown()

    fingerprint = features_hash()
    for split in ("train", "val"):
        rows = [e for e in index if e["split"] == split]
        np.savez(CACHE / f"features_{split}.npz",
                 X=np.stack([results[e["scan_id"]] for e in rows]),
                 names=np.array(FEATURE_NAMES),
                 scan_id=np.array([e["scan_id"] for e in rows]),
                 cls=np.array([e["degradation_class"] for e in rows]),
                 y0=np.array([e["onset_line"] for e in rows]),
                 pitch=np.array([e["pixel_size_nm"] for e in rows]),
                 first_obs=np.array([e["first_observable_line"] for e in rows]),
                 features_hash=fingerprint)
        print(f"wrote cache/features_{split}.npz: {len(rows)} scans x "
              f"{results[rows[0]['scan_id']].shape[0]} lines x {len(FEATURE_NAMES)} features")
    print(f"done in {(time.time() - start) / 60:.1f} min; features.py hash {fingerprint}")


if __name__ == "__main__":
    main()
