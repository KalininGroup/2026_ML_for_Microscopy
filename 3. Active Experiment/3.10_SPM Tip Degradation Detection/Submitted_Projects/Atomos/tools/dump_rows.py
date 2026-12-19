"""Save every train and val scan as plain arrays for fast development work.

Streams each encrypted .afmr scan once, line by line, exactly as the official
scorer does, and writes cache/rows/<scan_id>.npz holding:
  trace, retrace            (1024, 1024) float32 heights in nm
  split, scan_id, degradation_class, onset_line, pixel_size_nm
  first_observable_line, max_abs_D_nm   (when / how strongly damage shows)
  tip_params (JSON text), sample_category (ANALYSIS ONLY, never a detector input)
plus cache/rows/index.json with one small entry per scan.

Development data only: never run this on the blind-test scans.

Usage (PowerShell, from the challenge folder):
  .\setup_env.cmd python tools\dump_rows.py --limit 1    # smoke test, 1 scan
  .\setup_env.cmd python tools\dump_rows.py              # all 200 scans
Already-saved scans are skipped, so an interrupted run can simply be restarted.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # tools/ -> challenge folder
sys.path.insert(0, str(ROOT / "code"))              # make "evaluation" importable
from evaluation.row_container import open_rows      # official line-by-line reader

OUT = ROOT / "cache" / "rows"
SPLITS = {"train": "manifest_train.json", "val": "manifest_val.json"}
DUMMY = (0.0, [1.0, 0.0, 0.0, 0.0, 0.0])            # "not damaged, clean"


def stream_scan(path, entry):
    """Read one encrypted scan line by line; return (trace, retrace)."""
    ny, nx = entry["n_lines"], entry["n_columns"]
    trace = np.empty((ny, nx), dtype=np.float32)
    retrace = np.empty((ny, nx), dtype=np.float32)
    with open_rows(path, entry) as stream:
        for _ in range(ny):
            y, row_trace, row_retrace = stream.next_line()
            trace[y] = row_trace
            retrace[y] = row_retrace
            stream.submit(y, DUMMY)      # the container needs an answer before line y+1
    return trace, retrace


def summary(split, label):
    """The small per-scan record kept in the .npz and in index.json."""
    return {
        "scan_id": label["scan_id"],
        "split": split,
        "degradation_class": int(label["degradation_class"]),
        "onset_line": int(label["onset_line"]),
        "pixel_size_nm": float(label["pixel_size_nm"]),
        "first_observable_line": int(label.get("first_observable_line", -1)),
        "max_abs_D_nm": (None if label.get("max_abs_D_nm") is None
                         else float(label["max_abs_D_nm"])),
        "sample_category": label.get("sample_category", ""),   # analysis only
        "tip_params": label.get("tip_params") or {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after this many newly saved scans (0 = all)")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    index, saved = [], 0
    for split, label_file in SPLITS.items():
        gated = json.loads((ROOT / "data" / "gated" / split / "manifest.json").read_text())
        labels = {e["scan_id"]: e for e in json.loads(
            (ROOT / "data" / "release" / split / label_file).read_text())}

        for i, entry in enumerate(gated):
            scan_id = entry["scan_id"]
            info = summary(split, labels[scan_id])
            index.append(info)
            target = OUT / f"{scan_id}.npz"
            if target.exists():
                continue
            if args.limit and saved >= args.limit:
                continue

            start = time.time()
            trace, retrace = stream_scan(ROOT / "data" / "gated" / split / entry["file"], entry)
            partial = OUT / f"{scan_id}.partial.npz"
            np.savez(partial, trace=trace, retrace=retrace,
                     split=split, scan_id=scan_id,
                     degradation_class=info["degradation_class"],
                     onset_line=info["onset_line"],
                     pixel_size_nm=info["pixel_size_nm"],
                     first_observable_line=info["first_observable_line"],
                     max_abs_D_nm=np.nan if info["max_abs_D_nm"] is None else info["max_abs_D_nm"],
                     sample_category=info["sample_category"],
                     tip_params=json.dumps(info["tip_params"]))
            partial.replace(target)      # only a complete file gets the real name
            saved += 1
            print(f"{split} {i + 1:3d}/{len(gated)}  {scan_id}  class {info['degradation_class']}"
                  f"  onset {info['onset_line']:4d}  {info['pixel_size_nm']:.0f} nm/px"
                  f"  ({time.time() - start:.1f} s)", flush=True)

    (OUT / "index.json").write_text(json.dumps(index, indent=1))
    done = sum((OUT / f"{e['scan_id']}.npz").exists() for e in index)
    print(f"saved {saved} new scans; {done}/{len(index)} now in {OUT}")


if __name__ == "__main__":
    main()
