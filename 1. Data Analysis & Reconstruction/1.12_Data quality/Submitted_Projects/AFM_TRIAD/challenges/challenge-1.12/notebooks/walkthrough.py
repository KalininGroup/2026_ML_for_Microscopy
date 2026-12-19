"""Runnable walkthrough for Challenge 1.12 (script form; mirrored by walkthrough.ipynb).

Run:  G:\\michack-afm\\.venv\\Scripts\\python.exe notebooks\\walkthrough.py
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402

from afm_quality import (assess_image, explain_score, load_calibration,  # noqa: E402
                         load_corruption_config, load_scoring_config, resolve_data_dir)


def main() -> None:
    results = ROOT / "results"
    cfg = load_scoring_config()
    cal = load_calibration()
    real = pd.read_csv(results / "real_scores.csv")
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))

    print("=== 1. Cohort overview ===")
    print("n real scans:", len(real))
    print("Q median [min, max]:", round(real["score"].median(), 2),
          [round(real["score"].min(), 2), round(real["score"].max(), 2)])
    print("Session medians:", {k: round(v, 1) for k, v in summary["session_score_median"].items()})
    print("Orientation (best by band):", summary["orientation"]["best_by_band_counts"])
    print("Top 3 scans:")
    print(real.nlargest(3, "score")[["file", "session", "score", "sub_detail", "sub_noise", "sub_line", "sub_consistency"]].round(2).to_string(index=False))
    print("Bottom 3 scans:")
    print(real.nsmallest(3, "score")[["file", "session", "score", "sub_detail", "sub_noise", "sub_line", "sub_consistency"]].round(2).to_string(index=False))

    print("\n=== 2. Score one real NHF file with the engine ===")
    try:
        data_dir = resolve_data_dir(None)
        sample = data_dir / "Bob_A_19.nhf"
        if not sample.exists():
            files = sorted(data_dir.glob("*.nhf"))
            sample = files[0]
        res = assess_image(sample, config=cfg, calibration=cal)
        print(explain_score(res))
        rank = float((real["score"] < res["score"]).mean()) * 100.0
        print(f"Cohort percentile of this scan: {rank:.0f}%")
    except FileNotFoundError:
        print("Real NHF dataset not available; skipping single-file scoring demo.")
        print(explain_score(assess_image(tuple(pd.read_csv(ROOT / 'figures' / 'data' / 'fig01_source.csv').iloc[0:0].values) if False else None))) if False else None

    print("\n=== 3. Controlled corruption response (medians over 40 real scans) ===")
    cs = pd.read_csv(results / "corruption_summary.csv")
    for fam in ["noise", "row_offsets", "spikes_density", "blur"]:
        sub = cs[cs["corruption"] == fam][["level", "score_median", "rel_delta_median_pct", "frac_clean_gt_corrupted"]]
        print(f"\n{fam}:")
        print(sub.round(2).to_string(index=False))

    print("\n=== 4. Baseline comparison (median Spearman rho; negative = correct penalty) ===")
    sev = pd.read_csv(results / "metric_severity_correlation.csv")
    table = sev.pivot(index="metric", columns="corruption", values="median_rho").round(2)
    print(table.to_string())

    print("\n=== 5. Figures ===")
    for p in sorted((ROOT / "figures").glob("fig*.png")):
        print(p.name)


if __name__ == "__main__":
    main()
