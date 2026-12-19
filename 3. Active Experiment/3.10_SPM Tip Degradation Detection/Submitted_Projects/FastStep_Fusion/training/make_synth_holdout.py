# -*- coding: utf-8 -*-
"""Generate a fresh synthetic holdout (disjoint seed indices) as raw .npz scans + manifest + truth.

The holdout was streamed through the official raw scoring path with the decoy-replay causality audit
(score.py run --audit-cuts 1; see reports/v7_2_official.md).  Scans are indexed by idx; draw_meta uses
PCG64([BASE_SEED, idx]) so idx >= 2000 (and in particular our fresh holdout idx 2000..2079) is disjoint
from the 0..1999 synthetic scans used for training.

Requires the organizers' extracted participant package (NOT redistributed here):
    <package-root>/code/simulator/{surfaces,tips,twin}.py

Usage:
    python training/make_synth_holdout.py --package-root /path/to/extracted_package \
        --n 80 --start 2000 --workers 4 --out work/synth_holdout
Outputs:
    <out>/scans/scan_syn_XXXXX.npz   height_trace, height_retrace (float32, 1024 x 1024)
    <out>/truth/scan_syn_XXXXX.npz   true_surface, tip_radius_per_line
    <out>/manifest.json, <out>/meta.jsonl
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from synth_gen import draw_meta, load_simulator, regen_scan, true_radius_per_line  # noqa: E402

BASE_SEED = 20261215


def work(job):
    idx, out_scans, out_truth, base_seed, package_root = job
    surfaces, tips, twin, _bl = load_simulator(package_root)
    meta = draw_meta(idx, base_seed=base_seed)
    S, schedule, scan, smeta = regen_scan(meta, package_root, surfaces, tips, twin)
    trace = np.asarray(scan["height_trace"], np.float32)
    retrace = np.asarray(scan["height_retrace"], np.float32)
    R = true_radius_per_line(schedule).astype(np.float32)
    sid = f"scan_syn_{idx:05d}"
    np.savez(out_scans / f"{sid}.npz", height_trace=trace, height_retrace=retrace)
    np.savez(out_truth / f"{sid}.npz", true_surface=np.asarray(S, np.float32), tip_radius_per_line=R)
    pitch = float(meta["pitch"])
    entry = {
        "scan_id": sid, "file": f"{sid}.npz", "pixel_size_nm": pitch,
        "fov_nm": [1024.0 * pitch, 1024.0 * pitch], "nominal_R0_nm": 2.0, "nominal_alpha_deg": 15.0,
        "sample_source": "analytic", "sample_category": meta["cat"],
        "n_lines": int(trace.shape[0]), "n_columns": int(trace.shape[1]), "scan_angle_deg": 0,
        "degradation_class": int(meta["cls"]), "onset_line": int(smeta["onset_line"]),
        "tip_params": smeta.get("tip_params", {}), "meta": {k: meta[k] for k in ("idx", "cls", "kind", "cat", "pitch")},
    }
    return idx, entry


def main():
    ap = argparse.ArgumentParser(description="Generate a fresh synthetic holdout (raw scans + truth)")
    ap.add_argument("--package-root", required=True,
                    help="path to the extracted Challenge 3.10 participant package (contains code/simulator)")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="work/synth_holdout")
    ap.add_argument("--base-seed", type=int, default=BASE_SEED)
    args = ap.parse_args()
    out = Path(args.out)
    scans = out / "scans"
    truth = out / "truth"
    scans.mkdir(parents=True, exist_ok=True)
    truth.mkdir(parents=True, exist_ok=True)
    jobs = [(i, scans, truth, args.base_seed, args.package_root) for i in range(args.start, args.start + args.n)]
    t0 = time.time()
    entries = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (idx, entry) in enumerate(ex.map(work, jobs, chunksize=4), 1):
            entries.append(entry)
            if k % 20 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    entries.sort(key=lambda e: e["meta"]["idx"])
    (out / "manifest.json").write_text(json.dumps(entries, indent=1), encoding="utf-8")
    (out / "meta.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
                                    encoding="utf-8")
    print("wrote", out / "manifest.json", len(entries), "scans in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
