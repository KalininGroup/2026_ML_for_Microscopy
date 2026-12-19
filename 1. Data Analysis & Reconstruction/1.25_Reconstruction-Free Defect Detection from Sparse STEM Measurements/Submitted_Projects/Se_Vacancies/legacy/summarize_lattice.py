"""Summarize development and additional diagnostics without pooling them."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
out = root / "results" / "lattice_comparison"
out.mkdir(parents=True, exist_ok=True)
summary = []
all_rows = []
for role in ["development", "additional"]:
    with (root / "results" / f"lattice_{role}" / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    all_rows.extend(rows)
    for count in [1, 3, 6, 13]:
        for method in ["sparse_lattice_deficit", "nearest_then_lattice_deficit"]:
            group = [row for row in rows if int(row["pixels_per_8x8"]) == count and row["method"] == method]
            tp = sum(int(row["tp"]) for row in group)
            fp = sum(int(row["fp"]) for row in group)
            fn = sum(int(row["fn"]) for row in group)
            error_sum = sum(float(row["matched_error_sum_px"]) for row in group)
            summary.append(dict(status="PROVISIONAL_NO_OFFICIAL_SPLIT", role=role, method=method,
                fraction=count/64, frames=len(group), tp=tp, fp=fp, fn=fn,
                precision=tp/(tp+fp) if tp+fp else 0, recall=tp/(tp+fn),
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
                localization_error_px=error_sum/tp if tp else None,
                mean_runtime_seconds=float(np.mean([float(row["runtime_seconds"]) for row in group]))))
with (out / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)
(out / "summary.json").write_text(json.dumps(summary, indent=2))
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for role, row_axes in zip(["development", "additional"], axes):
    for method in ["sparse_lattice_deficit", "nearest_then_lattice_deficit"]:
        group = [row for row in summary if row["role"] == role and row["method"] == method]
        for ax, field in zip(row_axes, ["precision", "recall", "mean_runtime_seconds"]):
            ax.plot([100*row["fraction"] for row in group], [row[field] for row in group], marker="o", label=method)
            ax.set_xlabel("Measured pixels (%)")
            ax.set_ylabel(field)
            ax.set_title(role + " diagnostics")
            ax.grid(alpha=.25)
    row_axes[0].legend(fontsize=7)
fig.suptitle("Sparse lattice deficits vs matched reconstruction: provisional, unknown acquisition grouping")
fig.tight_layout()
fig.savefig(out / "budget_comparison.png", dpi=160)
plt.close(fig)
report = ["# Lattice-aware WSe2 comparison", "", "**Provisional diagnostics, not an official held-out challenge result.**", "",
    "The authors' Zenodo record confirms both non-background mask colors are defect-related classes. Their subtype names remain unresolved. Supplied class-0 box geometry is the evaluation target. See ../../research/label-verification.md.", "",
    "The previous bright-contrast rule missed nearly all annotated centers while finding normal bright lattice peaks. The follow-up fits local Bragg amplitudes from measured pixels and scores negative intensity residuals. Direct inference accumulates observed residuals into a defect-score map. The comparator completes actual intensity by nearest interpolation and scores deficits using the same periodic background. Both share a threshold, observed-data uncertainty factor and NMS. This is a matched readout comparison, not a comparison to trained FSHNet.", "",
    "| Role | Budget | Method | TP / FP / FN | Precision | Recall | F1 | Error (px) | Mean CPU (s) |",
    "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
for row in summary:
    err = f"{row['localization_error_px']:.2f}" if row["localization_error_px"] is not None else "undefined"
    report.append(f"| {row['role']} | {100*row['fraction']:.4f}% | {row['method']} | {row['tp']} / {row['fp']} / {row['fn']} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | {err} | {row['mean_runtime_seconds']:.2f} |")
report += ["", "## Interpretation and limits", "",
    "Precision/recall/F1 aggregate counts within each role, without pooling development and additional frames. Error is averaged only over matched predictions, so it must be read alongside misses and false positives. Sparse direct scores can suppress false alarms while missing unsupported defects at low budgets. At very low sampling, Fourier peak estimates and local support can become unstable. No calibrated probability, significance test or minimum useful budget is established.", "",
    "Configuration was frozen before lattice metrics. Development frames 1-3 informed the failure diagnosis; frames 4-5 are additional diagnostics under the same configuration. They are source filenames, not acquisition identities. Unknown sequence relationships preclude independent-acquisition generalization claims. No tiling, real-label fitting, pretrained weights, public submission or outreach. Official challenge masks and grouped splits remain unavailable in checked sources.", "",
    "The direct implementation uses dense FFT, coefficient and defect-score arrays; it is not claimed to have fully sparse computation. It does not complete the actual intensity image. The ideal periodic background is a physical nuisance model estimated from sparse observations. Nearest interpolation is a basic reconstruction baseline, not the best available reconstruction approach. Single-run CPU times include the shared model cost charged to each method and are affected by host load; no real-time claim.", "",
    "Settings and provenance: ../../lattice_config.json; per-frame metrics and inferred frequencies in ../lattice_development and ../lattice_additional; saved masks in ../../masks/provisional_block8_seed125. All comparisons share coordinate/value hashes. Source images remain unchanged.", "",
    "Reproduce: `./run.ps1 -Lattice -Sweep`, `./run.ps1 -Lattice -Additional`, then `./.venv/Scripts/python.exe summarize_lattice.py`. The project notebook includes controls and all comparisons."]
(out / "report.md").write_text("\n".join(report)+"\n")
for row in summary:
    print(f"{row['role']} {100*row['fraction']:.4f}% {row['method']} P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f}")
