"""Aggregate the saved real diagnostic, preserving its provisional status."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
out = root / "results" / "real_diagnostic_sweep"
with (out / "metrics.csv").open() as handle:
    rows = list(csv.DictReader(handle))
summary = []
for count in [1, 3, 6, 13]:
    for method in ["direct_sparse", "nearest_reconstruction"]:
        group = []
        for row in rows:
            if int(row["pixels_per_8x8"]) == count and row["method"] == method:
                group.append(row)
        assert len(group) == 3
        tp = sum(int(row["tp"]) for row in group)
        fp = sum(int(row["fp"]) for row in group)
        fn = sum(int(row["fn"]) for row in group)
        error_sum = sum(float(row["matched_error_sum_px"]) for row in group)
        seconds = np.array([float(row["runtime_seconds"]) for row in group])
        summary.append(dict(status="REAL_DIAGNOSTIC_ONLY_NOT_HELDOUT", method=method,
            fraction=count/64, frames=len(group), tp=tp, fp=fp, fn=fn,
            precision=tp/(tp+fp) if tp+fp else 0, recall=tp/(tp+fn),
            localization_error_px=error_sum/tp if tp else None,
            mean_runtime_seconds=float(seconds.mean()), min_runtime_seconds=float(seconds.min()),
            max_runtime_seconds=float(seconds.max())))
        for row in group:
            paired = []
            for other in rows:
                if other["image_id"] == row["image_id"] and other["pixels_per_8x8"] == row["pixels_per_8x8"]:
                    paired.append(other)
            assert len(paired) == 2
            assert paired[0]["observation_sha256"] == paired[1]["observation_sha256"]
            assert paired[0]["budget"] == paired[1]["budget"]
with (out / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)
(out / "summary.json").write_text(json.dumps(summary, indent=2))
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for method in ["direct_sparse", "nearest_reconstruction"]:
    group = [row for row in summary if row["method"] == method]
    fractions = [100*row["fraction"] for row in group]
    for ax, field, title in zip(axes, ["precision", "recall", "mean_runtime_seconds"],
                               ["Precision", "Recall", "Mean CPU time per frame (s)"]):
        ax.plot(fractions, [row[field] for row in group], marker="o", label=method)
        ax.set_xlabel("Measured pixels (%)")
        ax.set_ylabel(title)
        ax.grid(alpha=.25)
axes[0].legend(fontsize=8)
fig.suptitle("WSe2 three-frame diagnostic: provisional masks, no official held-out split")
fig.tight_layout()
fig.savefig(out / "budget_comparison.png", dpi=170)
plt.close(fig)
report = ["# Real WSe2 diagnostic", "",
    "**Provisional masks; no official held-out split or challenge score.** Three full 1024x1024 frames (source filenames 1, 2, 3), 447 supplied class-0 boxes. No training, real-label threshold tuning or tiling. No parent/acquisition IDs are inferred.", "",
    "| Measured pixels | Method | TP / FP / FN | Precision | Recall | Matched error (px) | Mean time (s/frame) |",
    "|---:|---|---:|---:|---:|---:|---:|"]
for row in summary:
    error_text = f"{row['localization_error_px']:.3f}" if row['localization_error_px'] is not None else "undefined (no matches)"
    report.append(f"| {100*row['fraction']:.4f}% | {row['method']} | {row['tp']} / {row['fp']} / {row['fn']} | {row['precision']:.5f} | {row['recall']:.5f} | {error_text} | {row['mean_runtime_seconds']:.3f} |")
report += ["", "Both methods use the same saved coordinate/value arrays; all 12 method pairs pass observation-hash equality. Reconstruction preserves all measured values exactly. Precision and recall aggregate counts across three diagnostic frames; location error averages true-positive distances only, so a low value can accompany many misses. Timings average one CPU inference measurement per frame, not timing replicates, and exclude IO/plotting/metrics.", "",
    "The fixed bright-contrast detector from the synthetic harness fails to transfer: many predicted points miss the supplied annotations. These results support debugging the detector, not a claim about reconstruction necessity or useful minimum measurement budgets. The two pipelines have different local feature calculations, so this is not an isolated reconstruction ablation.", "",
    "Target: all supplied class-0 YOLO boxes, not an invented RGB subtype. Box geometry agrees with connected foreground-union bounding rectangles; frame 3 includes a touching blue/green pair in one box. Palette biological meanings remain unverified. Matching tolerance 5 px, NMS 8 px and threshold 0.22 on uint8/255 intensity are provisional.", "",
    "Sampling: k=1,3,6,13 distinct pixels per 8x8 block, seeded and saved before inference. Only geometry follows the FSHNet reference; these are not official challenge masks. No added Poisson noise or resampling. See ../../research/search-findings.md for official-source evidence and remaining blockers.", "",
    "Artifacts: metrics.csv (frame-level), summary.csv/json (aggregate), audit.json (data hashes and annotation checks), run.json (settings), measurements_*.npz, predictions_*.npz, cases_*.png, budget_comparison.png."]
(out / "report.md").write_text("\n".join(report) + "\n")
print("All 12 method pairs share identical observed coordinates and values.")
for row in summary:
    print(f"{100*row['fraction']:7.4f}% {row['method']:24s} P={row['precision']:.5f} R={row['recall']:.5f} error={row['localization_error_px']} mean_s={row['mean_runtime_seconds']:.3f}")
