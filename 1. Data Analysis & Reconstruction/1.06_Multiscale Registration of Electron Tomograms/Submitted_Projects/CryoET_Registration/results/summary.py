"""Summarise the matched cohort in Table S1 and the displacement check in S3."""

import csv
from pathlib import Path
from statistics import fmean


def read_table(name):
    with Path(__file__).with_name(name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    transforms = read_table("G04_L15_display_transforms_zyx.csv")
    cohort = {r["source"] for r in transforms if r["status"] == "automatic"}
    scores = read_table("scores.csv")
    if len(cohort) != 12:
        raise ValueError("Expected twelve automatic high-to-medium matches")

    print("Stage         n     mean SSIM      mean SAD")
    for stage in ("initial", "control", "single", "mask", "gray", "final"):
        rows = [r for r in scores if r["stage"] == stage and r["field"] in cohort]
        if len(rows) != len(cohort) or {r["field"] for r in rows} != cohort:
            raise ValueError(f"Unmatched cohort at {stage}")
        ssim = fmean(float(r["ssim"]) for r in rows)
        sad = fmean(float(r["projection_sad"]) for r in rows)
        print(f"{stage:10}   {len(rows):2}      {ssim:.5f}      {sad:,.0f}")

    checks = read_table("tilt_checks.csv")
    if (len(checks) != len(cohort) or {r["field"] for r in checks} != cohort
            or any(int(r["n_tilts"]) != 20 for r in checks)):
        raise ValueError("Expected 20 withheld views per automatic field")
    for label, axes in (("lateral", "xy"), ("axial", "z")):
        keys = [f"ncc_{axis}_{side}8nm" for axis in axes for side in ("minus", "plus")]
        count = sum(float(r["ncc_fit"]) > max(float(r[k]) for k in keys) for r in checks)
        print(f"Fit exceeds every {label} shift of 8 nm in {count}/{len(checks)} fields.")


if __name__ == "__main__":
    main()
