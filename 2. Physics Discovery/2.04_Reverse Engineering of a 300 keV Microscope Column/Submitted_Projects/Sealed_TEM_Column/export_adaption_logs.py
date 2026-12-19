"""Export adaption_logs.csv from Seed 3 smokes + L1 seeds 1-10 summary."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "adaption_logs.csv"
SUMMARY = ROOT / "L1_seeds_1_10_summary.jsonl"

# Verified Seed-3 smoke tests (final wrap-up)
SEED3 = [
    dict(seed=3, level="L1", usable_settings="35/37", mag_locked=35,
         stage1_cost=73.88, stage2_cost=35.74, max_z=1.83,
         accuracy_score=0.380, interval_score=0.467, total_score=0.415,
         gate_outcome="ACCEPT", acq_used=0.0, wall_s=180,
         note="joint mag+rot; two-stage GN; 0.40 sigma floor"),
    dict(seed=3, level="L2", usable_settings="53/69", mag_locked=1,
         stage1_cost=112700.0, stage2_cost=113100.0, max_z=6.0,
         accuracy_score=0.397, interval_score=0.500, total_score=0.438,
         gate_outcome="REJECT_NOMINAL", acq_used=83.29, wall_s=3675,
         note="cam-only; condenser kills NCC; blind gate reject"),
    dict(seed=3, level="L3", usable_settings="50/50", mag_locked=0,
         stage1_cost=5210.0, stage2_cost=5192.0, max_z=6.0,
         accuracy_score=0.386, interval_score=0.484, total_score=0.425,
         gate_outcome="WALLCLOCK_NOMINAL", acq_used=60.36, wall_s=2741,
         note="50-setting cap; FIT_WALL_S=2700 abort mid-S2"),
]

FIELDS = [
    "seed", "level", "usable_settings", "mag_locked",
    "stage1_cost", "stage2_cost", "max_z",
    "accuracy_score", "interval_score", "total_score",
    "gate_outcome", "acq_used", "wall_s", "note",
]


def main() -> None:
    rows = list(SEED3)
    if SUMMARY.is_file():
        for line in SUMMARY.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            # First re-sweep partial (cam-only regression) + earlier numbers in jsonl
            fb = bool(r.get("fallback"))
            rows.append(dict(
                seed=r["seed"],
                level="L1",
                usable_settings=str(r.get("usable") or ""),
                mag_locked="",
                stage1_cost="",
                stage2_cost=r.get("data_cost") if r.get("data_cost") is not None else "",
                max_z=r.get("max_z") if r.get("max_z") is not None else "",
                accuracy_score=r.get("accuracy"),
                interval_score=r.get("interval"),
                total_score=r.get("total"),
                gate_outcome="REJECT_NOMINAL" if fb else "ACCEPT",
                acq_used=r.get("acq") if r.get("acq") is not None else "",
                wall_s=r.get("elapsed_s") if r.get("elapsed_s") is not None else "",
                note="from L1_seeds_1_10_summary.jsonl",
            ))

    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in FIELDS})
    print("wrote", OUT, "rows=", len(rows))


if __name__ == "__main__":
    main()
