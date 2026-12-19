"""Mean and standard deviation of every score over a track's successful runs (T4).

    python scripts/summarize_track.py --track B0      # -> results/b0_summary.json

The standard deviation is our noise level: in the report, a difference smaller
than 2x B0's standard deviation is "within noise" (plan T4).

The summary also records "device", the GPU of the runs (from each run's train_meta.json), because
seed noise differs between GPUs: run_agent.py refuses a B0 summary from another platform.
Two runs on different known GPUs are an error. A run without train_meta.json counts as unknown
(warning only); with no known GPU at all "device" is null.
"""

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from mh3._deps import read_rows  # noqa: E402
from mh3.config import KEEP_MIN_IOU_GAIN  # noqa: E402

# Printed first; every other numeric score that all rows have is summarised too.
KEYS = ("iou_martensite", "iou_ferrite", "miou", "precision_martensite",
        "recall_martensite", "frac_err_pp", "frac_mae_pp")


def results_root():
    """Same rule as the logbook (mh3._deps.read_rows): $MH3_RESULTS, else results/."""
    return os.environ.get("MH3_RESULTS", "results")


def run_device(root, run_id):
    """The GPU in the run's train_meta.json: live layout runs/<id>/, registry layout train_runs/<id>/."""
    for sub in ("runs", "train_runs"):
        path = os.path.join(root, sub, run_id, "train_meta.json")
        if os.path.exists(path):
            with open(path) as fh:
                return json.load(fh).get("device")
    return None


def track_device(rows, root):
    devices = {r["run_id"]: run_device(root, r["run_id"]) for r in rows}
    known = sorted({d for d in devices.values() if d})
    if len(known) > 1:
        raise ValueError("the runs trained on different GPUs: "
                         + ", ".join(f"{rid}={d}" for rid, d in devices.items()))
    unknown = [rid for rid, d in devices.items() if not d]
    if unknown:
        print(f"warning: no device in train_meta.json for {', '.join(unknown)}", file=sys.stderr)
    return known[0] if known else None


def build_summary(track, root):
    """Mean and std of every score over the track's successful runs, plus the runs' GPU."""
    rows = [r for r in read_rows(track, root) if r.get("status") == "ok" and r.get("val")]
    if not rows:
        raise ValueError(f"no successful rows in {os.path.join(root, 'logbook', track + '.jsonl')}")
    summary = {"track": track, "n_runs": len(rows),
               "seeds": [r.get("seed") for r in rows], "run_ids": [r["run_id"] for r in rows],
               "gpu_seconds_mean": statistics.mean(r["gpu_seconds"] for r in rows),
               "device": track_device(rows, root)}
    extra = sorted(k for k in rows[0]["val"] if k not in KEYS and k != "n_images"
                   and all(isinstance(r["val"].get(k), (int, float)) for r in rows))
    for k in KEYS + tuple(extra):
        vals = [r["val"][k] for r in rows]
        summary[k] = {"mean": statistics.mean(vals),
                      "std": statistics.stdev(vals) if len(vals) > 1 else 0.0}
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="B0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = results_root()
    try:
        summary = build_summary(args.track, root)
    except ValueError as e:
        sys.exit(f"{args.track}: {e}")
    if summary["device"] is None:
        print("warning: no run has a device: the summary gets \"device\": null and run_agent.py cannot "
              "check the platform", file=sys.stderr)
    out = args.out or os.path.join(root, f"{args.track.lower()}_summary.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"{args.track}: {summary['n_runs']} runs on {summary['device'] or 'an unknown GPU'}")
    for k in KEYS:
        print(f"  {k:<22} {summary[k]['mean']:.4f} +/- {summary[k]['std']:.4f}")
    noise = 2 * summary["iou_martensite"]["std"]
    extra = [k for k, v in summary.items() if isinstance(v, dict) and k not in KEYS]
    if extra:
        print(f"  (+ {len(extra)} more scores in the summary file)")
    print(f"2 x std of martensite IoU = {noise:.4f}  (keep threshold in config.py: {KEEP_MIN_IOU_GAIN})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
