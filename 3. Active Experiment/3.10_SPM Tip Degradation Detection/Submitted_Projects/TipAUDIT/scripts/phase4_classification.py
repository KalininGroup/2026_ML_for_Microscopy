"""Phase 4: damage-type confusion matrices of the combined detector.

    .\\py.cmd scripts\\phase4_classification.py

Uses what evaluate.py saved for the streamed runs (results/runs/, results/metrics.json):
the alarm threshold set on the training scans and the class probabilities on the last
line of every scan. Scoring follows the organizers: no alarm = clean, otherwise the most
probable of the four damage types on the last line; macro-F1 over the five classes.

For comparison, a two-rule baseline on the same alarms: "raised by the spike alarm ->
debris pickup (the most common abrupt type), otherwise -> gradual blunting", and the
ceiling: every alarmed scan typed correctly.
Writes results/phase4_classification.md and results/figures/phase4_confusion.png.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.detectors import combined_settings
from tipdet.io import CLASS_NAMES, load_manifest
from evaluation import metrics

INK, INK2 = "#191919", "#666666"
SHORT = ["clean", "blunting", "fracture", "double tip", "debris"]


def load(split, tau):
    entries = load_manifest(split)
    runs = {name: np.load(paths.RESULTS / "runs" / f"{name}_{split}.npz") for name in ("combined", "spike")}
    by_id = {name: {sid: i for i, sid in enumerate(run["scan_id"].tolist())} for name, run in runs.items()}
    t_spike = combined_settings()["t_spike"]
    rows = []
    for entry in entries:
        i = by_id["combined"][entry["scan_id"]]
        p = runs["combined"]["p_deg"][i]
        alarm = metrics.predicted_onset(p, tau)
        ours = metrics.predicted_class(alarm, runs["combined"]["final_class_probs"][i])
        rule = 0
        if alarm >= 0:
            q = runs["spike"]["p_deg"][by_id["spike"][entry["scan_id"]]][alarm]
            ratio = 4.0 * q / (1.0 - q)                      # SpikeDetector: p = ratio / (ratio + 4)
            rule = 4 if ratio > t_spike else 1
        truth = entry["label"]["degradation_class"]
        rows.append((truth, ours, rule, truth if (alarm >= 0 and truth > 0) else (0 if alarm < 0 else ours)))
    return np.array(rows)


def main():
    tau = json.loads((paths.RESULTS / "metrics.json").read_text())["combined"]["train_tau_from_train"]["tau"]
    text = ["# Phase 4 - damage-type classification", "",
            "Combined detector, streamed, alarm threshold set on the training scans. Macro-F1 over the "
            "five classes; a damaged scan without an alarm counts as predicted clean.", "",
            "| Scans | Two-rule baseline | Ours | Ceiling (every alarmed scan typed correctly) |",
            "| --- | --- | --- | --- |"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, split, title in ((axes[0], "train", "Training scans (150)"), (axes[1], "val", "Validation scans (50)")):
        rows = load(split, tau)
        scores = [metrics.macro_f1(rows[:, 0], rows[:, k]) for k in (2, 1, 3)]
        text.append(f"| {title} | {scores[0]:.2f} | {scores[1]:.2f} | {scores[2]:.2f} |")
        confusion = metrics.confusion_matrix(rows[:, 0], rows[:, 1])
        per_class = metrics.f1_per_class(confusion)
        text += ["", f"Confusion matrix, {title.lower()} (rows: true type, columns: our answer):", "",
                 "| True type | " + " | ".join(SHORT) + " | F1 |", "|" + " --- |" * 7]
        for c in range(5):
            text.append(f"| {SHORT[c]} | " + " | ".join(str(int(v)) for v in confusion[c]) + f" | {per_class[c]:.2f} |")
        share = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for r in range(5):
            for c in range(5):
                if confusion[r, c]:
                    ax.text(c, r, str(int(confusion[r, c])), ha="center", va="center", fontsize=12,
                            color="white" if share[r, c] > 0.55 else INK)
        ax.set_xticks(range(5), SHORT)
        ax.set_yticks(range(5), SHORT)
        ax.set_xlabel("our answer", color=INK2)
        ax.set_ylabel("true type", color=INK2)
        ax.set_title(f"{title}: macro-F1 {scores[1]:.2f}", loc="left", fontsize=11, color=INK)
        ax.tick_params(colors=INK2, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    # the table rows were appended in between; move the two summary rows up under the header
    summary = [line for line in text if line.startswith("| Training scans") or line.startswith("| Validation scans")]
    body = [line for line in text[6:] if line not in summary]
    text = text[:6] + summary + body
    fig.suptitle("Damage type: what we answer for each true type (number of scans; 'clean' column = no alarm)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(paths.FIGURES / "phase4_confusion.png", dpi=130)
    (paths.RESULTS / "phase4_classification.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
