"""Generate the Phase 2 publication-quality figure suite."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "official" / "challenges" / "05-sample-instrument-beam" / "data"
RESULTS = ROOT / "results" / "phase2"
FIGURES = ROOT / "figures" / "phase2" / "publication"
ORIGINS = ["sample", "instrument", "beam"]
COLORS = {"sample": "#2A9D8F", "instrument": "#E76F51", "beam": "#457B9D"}
NEUTRAL = "#606060"


def style() -> None:
    sns.set_theme(style="white", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "lines.linewidth": 1.8,
        }
    )


def save_all(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", dpi=300 if suffix == "png" else None, bbox_inches="tight")


def representative_sequences() -> None:
    selected = [("case-031", "sample"), ("case-055", "instrument"), ("case-050", "beam")]
    fig, axes = plt.subplots(3, 5, figsize=(12.5, 7.7), constrained_layout=True)
    for row, (case, origin) in enumerate(selected):
        frames = np.load(DATA / "series" / f"{case}.npz")["frames"].astype(float)
        lo, hi = np.percentile(frames, [0.5, 99.5])
        for index, ax in enumerate(axes[row]):
            ax.imshow(frames[index], cmap="gray", vmin=lo, vmax=hi)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(COLORS[origin])
                spine.set_linewidth(2.0 if index == 0 else 0.8)
            if row == 0:
                ax.set_title(f"Frame {index + 1}")
        axes[row, 0].set_ylabel(f"{origin}\n{case}", color=COLORS[origin], fontsize=11, weight="bold")
    fig.suptitle("Representative five-frame TEM sequences", fontsize=14)
    save_all(fig, "representative_sequences")
    plt.close(fig)


def temporal_changes() -> None:
    traces = pd.read_csv(RESULTS / "temporal_traces_all_cases.csv")
    selected = [("case-031", "sample"), ("case-055", "instrument"), ("case-050", "beam")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for case, origin in selected:
        subset = traces[traces.case == case]
        axes[0].plot(
            subset.frame,
            subset.noise_corrected_change,
            marker="o",
            color=COLORS[origin],
            label=f"{origin}: {case}",
        )
        axes[1].plot(
            subset.frame,
            subset.fft_high_fraction,
            marker="o",
            color=COLORS[origin],
            label=f"{origin}: {case}",
        )
    axes[0].set(
        xlabel="Frame",
        ylabel="Noise-corrected structural change",
        title="Registered structural evolution",
        xticks=np.arange(1, 6),
    )
    axes[1].set(
        xlabel="Frame",
        ylabel="High-frequency power fraction",
        title="Fourier evolution",
        xticks=np.arange(1, 6),
    )
    axes[1].legend(frameon=False, loc="best")
    save_all(fig, "temporal_structural_fourier_changes")
    plt.close(fig)


def feature_distributions() -> None:
    data = pd.read_csv(RESULTS / "features_v2_all_cases.csv")
    dev = data[data.split == "dev"].copy()
    selected = [
        ("stage_alignment_gain", "Stage-alignment gain"),
        ("noise_corrected_change_end", "Structural change at frame 5"),
        ("fft_power_redistribution", "Fourier power redistribution"),
        ("change_abruptness", "Temporal abruptness"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), constrained_layout=True)
    for ax, (feature, label) in zip(axes.flat, selected):
        sns.boxplot(
            data=dev,
            x="origin",
            y=feature,
            order=ORIGINS,
            hue="origin",
            palette=COLORS,
            legend=False,
            showfliers=False,
            ax=ax,
        )
        sns.stripplot(
            data=dev,
            x="origin",
            y=feature,
            order=ORIGINS,
            hue="origin",
            palette=COLORS,
            legend=False,
            jitter=0.15,
            edgecolor="white",
            linewidth=0.5,
            size=5,
            ax=ax,
        )
        ax.set(xlabel="", ylabel=label, title=label)
    save_all(fig, "feature_distributions_by_class")
    plt.close(fig)


def confusion_comparison() -> None:
    baseline = pd.read_csv(ROOT / "results" / "baseline_dev_case_audit.csv")
    predictions = pd.read_csv(RESULTS / "oof_predictions.csv")
    improved = predictions[
        (predictions.model == "lda_with_specimen")
        & (predictions.protocol == "repeated_stratified")
    ]
    matrices = [
        confusion_matrix(baseline.origin, baseline.baseline_prediction, labels=ORIGINS),
        confusion_matrix(improved.origin, improved.prediction, labels=ORIGINS),
    ]
    titles = ["Official baseline", "Shrinkage LDA, repeated OOF"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), constrained_layout=True)
    for ax, matrix, title in zip(axes, matrices, titles):
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=ORIGINS,
            yticklabels=ORIGINS,
            square=True,
            ax=ax,
        )
        ax.set(xlabel="Predicted origin", ylabel="True origin", title=title)
    save_all(fig, "baseline_vs_improved_confusion")
    plt.close(fig)


def model_performance() -> None:
    performance = pd.read_csv(RESULTS / "model_performance.csv")
    performance = performance[performance.protocol.isin(["repeated_stratified", "leave_one_specimen_out"])].copy()
    performance["model_label"] = (
        performance.model.str.replace("_no_specimen", "", regex=False)
        .str.replace("_with_specimen", " + specimen", regex=False)
        .str.replace("gradient_boosting", "boosting", regex=False)
    )
    order = [
        "rule",
        "logistic",
        "logistic + specimen",
        "lda",
        "lda + specimen",
        "boosting",
        "boosting + specimen",
        "hybrid",
        "hybrid + specimen",
    ]
    protocol_colors = {
        "repeated_stratified": "#457B9D",
        "leave_one_specimen_out": "#A8DADC",
    }
    fig, ax = plt.subplots(figsize=(11.5, 5.0), constrained_layout=True)
    x = np.arange(len(order))
    width = 0.36
    for offset, protocol in [(-width / 2, "repeated_stratified"), (width / 2, "leave_one_specimen_out")]:
        subset = performance[performance.protocol == protocol].set_index("model_label").reindex(order)
        ax.bar(
            x + offset,
            subset.challenge_style_score,
            width,
            label=protocol.replace("_", " "),
            color=protocol_colors[protocol],
        )
    ax.axhline(51.19, color=NEUTRAL, lw=1.4, label="official baseline on development")
    ax.set_xticks(x, order, rotation=28, ha="right")
    ax.set(
        ylabel="Challenge-style score",
        xlabel="Model",
        title="Cross-validated performance separates in-distribution and specimen-transfer tests",
    )
    ax.legend(frameon=False, ncol=3)
    save_all(fig, "model_performance_comparison")
    plt.close(fig)


def feature_family_importance() -> None:
    ablation = pd.read_csv(RESULTS / "feature_family_ablation.csv")
    full = float(ablation.loc[ablation.ablation == "full_feature_set", "challenge_style_score"].iloc[0])
    removed = ablation[ablation.ablation != "full_feature_set"].copy()
    removed["family"] = removed.ablation.str.replace("remove_", "", regex=False).str.replace("_", " ")
    removed["score_drop"] = full - removed.challenge_style_score
    removed = removed.sort_values("score_drop")
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    colors = ["#D95F59" if value > 0 else "#5AAE61" for value in removed.score_drop]
    ax.barh(removed.family, removed.score_drop, color=colors)
    ax.axvline(0, color=NEUTRAL, lw=1.0)
    ax.set(
        xlabel="Decrease in repeated-CV challenge score when removed",
        ylabel="Feature family",
        title="Feature-family ablation, logistic regression",
    )
    save_all(fig, "feature_family_importance")
    plt.close(fig)


def uncertainty_curve() -> None:
    predictions = pd.read_csv(RESULTS / "oof_predictions.csv")
    best = predictions[
        (predictions.model == "lda_with_specimen")
        & (predictions.protocol == "repeated_stratified")
    ].copy()
    probability_columns = [f"p_{origin}" for origin in ORIGINS]
    best["confidence"] = best[probability_columns].max(axis=1)
    best["correct"] = best.prediction == best.origin
    thresholds = np.linspace(0.34, 0.90, 15)
    rows = []
    for threshold in thresholds:
        kept = best[best.confidence >= threshold]
        rows.append(
            {
                "confidence_threshold": threshold,
                "coverage": len(kept) / len(best),
                "accuracy": float(kept.correct.mean()) if len(kept) else np.nan,
                "n_cases": len(kept),
            }
        )
    curve = pd.DataFrame(rows)
    curve.to_csv(RESULTS / "uncertainty_coverage.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
    valid = curve.dropna()
    ax.plot(valid.coverage, valid.accuracy, marker="o", color="#457B9D")
    for index, target in enumerate([0.34, 0.50, 0.66, 0.82]):
        row = valid.iloc[(valid.confidence_threshold - target).abs().argmin()]
        offset = (5, 7 if index % 2 == 0 else -13)
        ax.annotate(
            f"p≥{row.confidence_threshold:.2f}",
            (row.coverage, row.accuracy),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
        )
    ax.set(
        xlabel="Coverage (fraction receiving a label)",
        ylabel="OOF accuracy among labeled cases",
        title="Uncertainty-aware abstention trade-off",
        xlim=(0, 1.03),
        ylim=(0, 1.03),
    )
    save_all(fig, "uncertainty_coverage")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    style()
    representative_sequences()
    temporal_changes()
    feature_distributions()
    confusion_comparison()
    model_performance()
    feature_family_importance()
    uncertainty_curve()
    print(f"Generated {len(list(FIGURES.glob('*.png')))} publication PNG figures")


if __name__ == "__main__":
    main()
