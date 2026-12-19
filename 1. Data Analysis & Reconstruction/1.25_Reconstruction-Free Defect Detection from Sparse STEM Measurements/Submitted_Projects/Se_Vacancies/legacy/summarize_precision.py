"""Aggregate calibrated and common-threshold diagnostics without mixing development and expansion."""
import csv
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

root = Path(__file__).resolve().parent
font_path = Path(os.environ.get("TNR_FONT_DIR", "C:/Windows/Fonts")) / "times.ttf"
assert font_path.exists(), "Times New Roman is required; set TNR_FONT_DIR."
font_manager.fontManager.addfont(font_path)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
out = root / "results" / "precision_comparison"
out.mkdir(parents=True, exist_ok=True)
summary = []
reconstruction = []
for role in ["development", "expanded"]:
    with (root / "results" / f"precision_{role}" / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    keys = sorted({(r["method"], r["policy"], int(r["pixels_per_8x8"])) for r in rows})
    for method, policy, count in keys:
        group = [r for r in rows if r["method"] == method and r["policy"] == policy and int(r["pixels_per_8x8"]) == count]
        tp = sum(int(r["tp"]) for r in group)
        fp = sum(int(r["fp"]) for r in group)
        fn = sum(int(r["fn"]) for r in group)
        error = sum(float(r["matched_error_sum_px"]) for r in group)
        summary.append(dict(role=role, method=method, policy=policy, fraction=count/64, frames=len(group),
            threshold=float(group[0]["threshold"]), tp=tp, fp=fp, fn=fn,
            precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn),
            f1=2*tp/(2*tp+fp+fn) if tp+fp else 0,
            f05=1.25*tp/(1.25*tp+.25*fn+fp) if tp+fp else 0,
            localization_error_px=error/tp if tp else None,
            mean_runtime_seconds=float(np.mean([float(r["runtime_seconds"]) for r in group]))))
    with (root / "results" / f"precision_{role}" / "inference.csv").open() as handle:
        inference = list(csv.DictReader(handle))
    for count in [1, 3, 6, 13]:
        for method in ["nearest_lattice_sites", "harmonic_lattice_sites"]:
            group = [r for r in inference if int(r["pixels_per_8x8"]) == count and r["method"] == method]
            reconstruction.append(dict(role=role, method=method, fraction=count/64, frames=len(group),
                mean_unknown_rmse=float(np.mean([float(r["unknown_pixel_rmse"]) for r in group])),
                mean_unknown_psnr_db=float(np.mean([float(r["unknown_pixel_psnr_db"]) for r in group]))))
for name, records in [("summary", summary), ("reconstruction", reconstruction)]:
    (out / f"{name}.json").write_text(json.dumps(records, indent=2))
    with (out / f"{name}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
labels = {"lattice_site_direct": "Direct, lattice sites", "nearest_lattice_sites": "Nearest reconstruction", "harmonic_lattice_sites": "Harmonic reconstruction", "legacy_direct": "Earlier direct (fixed 3)"}
for method, policy in [("legacy_direct", "legacy_fixed3"), ("lattice_site_direct", "development_calibrated"), ("nearest_lattice_sites", "development_calibrated"), ("harmonic_lattice_sites", "development_calibrated")]:
    group = [r for r in summary if r["role"] == "expanded" and r["method"] == method and r["policy"] == policy]
    for ax, metric in zip(axes, ["precision", "recall", "f05"]):
        ax.plot([100*r["fraction"] for r in group], [r[metric] for r in group], "o-", label=labels[method])
        ax.set_xlabel("Measured pixels (%)")
        ax.set_ylabel({"precision": "Precision", "recall": "Recall", "f05": "F0.5"}[metric])
        ax.grid(alpha=.25)
axes[0].legend(fontsize=12)
fig.suptitle("Twenty additional source frames: frozen calibration, provisional grouping")
fig.tight_layout()
fig.savefig(out / "expanded_budget_comparison.png", dpi=180)
plt.close(fig)
fig, ax = plt.subplots(figsize=(7, 4))
for method in ["nearest_lattice_sites", "harmonic_lattice_sites"]:
    group = [r for r in reconstruction if r["role"] == "expanded" and r["method"] == method]
    ax.plot([100*r["fraction"] for r in group], [r["mean_unknown_rmse"] for r in group], "o-", label=labels[method])
ax.set_xlabel("Measured pixels (%)")
ax.set_ylabel("Unmeasured-pixel RMSE (uint8/255)")
ax.legend(fontsize=12)
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(out / "reconstruction_rmse.png", dpi=180)
plt.close(fig)
report = ["# Expanded precision study (provisional)", "", "Report font: Times New Roman, 12 pt in the styled PDF/HTML. GitHub controls Markdown rendering.", "",
    "Twenty new, byte-distinct source frames (6-25) are evaluated separately from development frames 1-3. Files 4-5 belong to the prior diagnostic checkpoint. No acquisition IDs, official split or independent sequence relationships are inferred.", "",
    "The refined detector gates candidates to peaks of the predicted periodic lattice. Each method receives the same development-only threshold-selection opportunity: maximize F0.5 subject to development recall >=0.25; if infeasible, maximize F0.5 and record the failed constraint. Expanded labels do not select thresholds. Common-threshold-3 results are retained to separate gating from threshold changes.", "",
    "The stronger comparator reconstructs actual intensity from the shared periodic background plus harmonic completion of measured residuals, enforcing observed values after every update. Nearest reconstruction is retained. Reconstruction RMSE/PSNR use only unmeasured reference pixels after inference; reference pixels do not guide reconstruction or detection.", "",
    "| Budget | Method/policy | TP / FP / FN | Precision | Recall | F1 | F0.5 | Error px | Mean CPU s |",
    "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
for row in summary:
    if row["role"] != "expanded" or row["policy"] not in ["development_calibrated", "legacy_fixed3"]:
        continue
    precision_text = f"{row['precision']:.3f}" if row["precision"] is not None else "undefined"
    error_text = f"{row['localization_error_px']:.2f}" if row["localization_error_px"] is not None else "undefined"
    report.append(f"| {100*row['fraction']:.4f}% | {labels[row['method']]} | {row['tp']} / {row['fp']} / {row['fn']} | {precision_text} | {row['recall']:.3f} | {row['f1']:.3f} | {row['f05']:.3f} | {error_text} | {row['mean_runtime_seconds']:.2f} |")
report += ["", "High precision can reduce recall substantially; matched localization errors must be interpreted with misses and false positives. Low-budget calibration can fail its recall constraint, and low-budget performance remains a failure condition. The harmonic baseline can outperform direct detection; this study does not establish that reconstruction is unnecessary.", "",
    "All methods use identical observed coordinates/values, masks and periodic-background fit. Only development labels calibrate the thresholds. No tiling or external weights/code are used. Masks, physical calibration, target subtype names and official grouping remain unresolved. Runtime is single-run CPU under variable host load, not a real-time claim.", "",
    "Full common-threshold/calibrated tables: summary.csv; reconstruction quality: reconstruction.csv; frame-level metrics and saved candidates: precision_development and precision_expanded folders. Config and calibration hashes bind the expanded run to frozen choices."]
(out / "report.md").write_text("\n".join(report)+"\n")
print(f"Summarized {len(summary)} detection groups and {len(reconstruction)} reconstruction groups")
