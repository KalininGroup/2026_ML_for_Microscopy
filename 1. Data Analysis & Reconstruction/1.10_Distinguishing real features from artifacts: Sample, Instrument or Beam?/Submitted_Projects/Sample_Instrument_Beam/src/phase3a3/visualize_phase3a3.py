"""Publication-quality diagnostic figures for the Phase 3A.3 audit."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3a3"
FIGURES = RESULTS / "figures"
METHOD_COLORS = {"ideal": "#2A9D8F", "stage_only": "#6B7280", "estimated": "#E76F51"}
MECHANISM_COLORS = {
    "negative": "#6B7280",
    "optical_step": "#D55E00",
    "reversible_optical": "#CC79A7",
    "slow_optical": "#E69F00",
    "progressive_damage": "#0072B2",
}


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    for extension in ("png", "svg", "pdf"):
        fig.savefig(FIGURES / f"{name}.{extension}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def registration_figure(table: pd.DataFrame, auc: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
    methods = ["ideal", "stage_only", "estimated"]
    values = [table.loc[table.method.eq(method), "registration_rmse_px"] for method in methods]
    box = axes[0].boxplot(values, tick_labels=["Ground truth", "Stage only", "Estimated"], patch_artist=True, showfliers=False)
    for patch, method in zip(box["boxes"], methods):
        patch.set_facecolor(METHOD_COLORS[method])
        patch.set_alpha(0.35)
        patch.set_edgecolor(METHOD_COLORS[method])
    axes[0].set(title="Registration error", ylabel="RMSE (pixels)")

    estimated = table[table.method.eq("estimated")]
    groups = [
        estimated.loc[~estimated.outside_search_radius, "registration_rmse_px"],
        estimated.loc[estimated.outside_search_radius, "registration_rmse_px"],
    ]
    box2 = axes[1].boxplot(groups, tick_labels=["Inside radius", "Outside radius"], patch_artist=True, showfliers=False)
    for patch, color in zip(box2["boxes"], ["#457B9D", "#E76F51"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor(color)
    axes[1].set(title="Estimated registration limits", ylabel="RMSE (pixels)")

    auc_ordered = auc.set_index("method").loc[methods].reset_index()
    axes[2].bar(
        ["Ground truth", "Stage only", "Estimated"],
        auc_ordered.drift_auc_all_noncoherent_controls,
        color=[METHOD_COLORS[m] for m in methods],
    )
    axes[2].axhline(0.5, color="#777777", linewidth=1)
    axes[2].set(title="Coherent-drift discrimination", ylabel="ROC AUC", ylim=(0, 1.05))
    for index, value in enumerate(auc_ordered.drift_auc_all_noncoherent_controls):
        axes[2].text(index, value + 0.03, f"{value:.2f}", ha="center")
    for ax in axes:
        ax.tick_params(axis="x", rotation=18)
    fig.suptitle("End-to-end validation separates ideal and image-estimated registration", fontweight="bold")
    save(fig, "registration_recovery_and_drift")


def detector_figure(table: pd.DataFrame) -> None:
    estimated = table[table.registration.eq("estimated")].copy()
    order = ["unperturbed_crystalline", "bright_specimen_fixed", "column_negative", "column_positive", "hot_pixel"]
    labels = ["Unperturbed", "Bright specimen", "Negative column", "Positive column", "Hot pixel"]
    colors = ["#6B7280", "#457B9D", "#8C564B", "#D55E00", "#E69F00"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    rng = np.random.default_rng(303)
    for stage_index, stage in enumerate(("static", "small")):
        offset = (-0.16, 0.16)[stage_index]
        for index, scenario in enumerate(order):
            values = estimated.loc[
                estimated.scenario.eq(scenario) & estimated.stage_path.eq(stage), "detector_evidence"
            ].to_numpy()
            axes[0].scatter(
                index + offset + rng.normal(0, 0.025, len(values)), values,
                s=22, alpha=0.75, color=colors[index], marker=("o", "s")[stage_index],
                label=(stage.capitalize() if index == 0 else None),
            )
            axes[0].plot([index + offset - 0.10, index + offset + 0.10], [np.median(values)] * 2, color=colors[index], linewidth=2)
    axes[0].axhline(0, color="#777777", linewidth=0.8)
    axes[0].set_xticks(range(len(order)), labels, rotation=24, ha="right")
    axes[0].set(title="Continuous detector-coordinate evidence", ylabel="Evidence score")
    axes[0].legend(frameon=False)

    component_rows = []
    for scenario in order:
        group = estimated[estimated.scenario.eq(scenario)]
        component_rows.append(
            (
                float(group.detector_column_before_registration.median() + group.detector_pixel_before_registration.median()),
                float(group.specimen_column_after_registration.median() + group.specimen_pixel_after_registration.median()),
            )
        )
    x = np.arange(len(order))
    width = 0.35
    axes[1].bar(x - width / 2, [row[0] for row in component_rows], width, color="#6B7280", label="Detector coordinates")
    axes[1].bar(x + width / 2, [row[1] for row in component_rows], width, color="#2A9D8F", label="After specimen alignment")
    axes[1].set_xticks(x, labels, rotation=24, ha="right")
    axes[1].set(title="Persistence before and after alignment", ylabel="Median pixel + column excess")
    axes[1].legend(frameon=False)
    fig.suptitle("Detector evidence depends on motion and registration identifiability", fontweight="bold")
    save(fig, "detector_coordinate_robustness")


def temporal_figure(table: pd.DataFrame) -> None:
    order = ["negative", "optical_step", "reversible_optical", "slow_optical", "progressive_damage"]
    labels = ["Unperturbed", "Optical step", "Reversible", "Slow optical", "Progressive damage"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    groups = [table.loc[table.mechanism.eq(mechanism), "temporal_shape_score"] for mechanism in order]
    box = axes[0].boxplot(groups, tick_labels=labels, patch_artist=True, showfliers=False)
    for patch, mechanism in zip(box["boxes"], order):
        patch.set_facecolor(MECHANISM_COLORS[mechanism])
        patch.set_alpha(0.35)
        patch.set_edgecolor(MECHANISM_COLORS[mechanism])
    axes[0].axhline(0, color="#777777", linewidth=0.8)
    axes[0].set(title="Temporal-shape heuristic", ylabel="Step-over-dose evidence")
    axes[0].tick_params(axis="x", rotation=24)

    for mechanism in order:
        group = table[table.mechanism.eq(mechanism)]
        axes[1].scatter(
            group.minimum_nonzero_raw_signal_range,
            group.temporal_shape_score,
            s=25,
            alpha=0.70,
            color=MECHANISM_COLORS[mechanism],
            label=mechanism.replace("_", " "),
        )
    axes[1].set_xscale("log")
    axes[1].axhline(0, color="#777777", linewidth=0.8)
    axes[1].set(title="Small-range normalization sensitivity", xlabel="Smallest raw trajectory range", ylabel="Temporal-shape score")
    axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle("Five-frame trajectory evidence is heuristic and noise-sensitive", fontweight="bold")
    save(fig, "temporal_shape_robustness")


def azimuth_figure(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    colors = {"crystalline": "#E76F51", "amorphous": "#457B9D"}
    for texture, group in table.groupby("texture"):
        stats = group.groupby("astigmatism_surrogate_azimuth_deg").quadrupole_step.agg(["median", "min", "max"]).reset_index()
        ax.plot(stats.astigmatism_surrogate_azimuth_deg, stats["median"], "o-", color=colors[texture], linewidth=1.8, label=texture)
        ax.fill_between(stats.astigmatism_surrogate_azimuth_deg, stats["min"], stats["max"], color=colors[texture], alpha=0.16)
    ax.set(
        title="Quadrupole response varies with surrogate azimuth",
        xlabel="Anisotropic-transfer azimuth (degrees)",
        ylabel="Fourier quadrupole step",
        xticks=np.arange(0, 180, 30),
        xlim=(0, 165),
    )
    ax.legend(frameon=False)
    ax.text(0.99, 0.02, "Horizontal Fourier-axis wedge excluded", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#555555")
    save(fig, "quadrupole_azimuth_sensitivity")


def main() -> None:
    configure()
    FIGURES.mkdir(parents=True, exist_ok=True)
    registration = pd.read_csv(RESULTS / "end_to_end_registration_cases.csv")
    auc = pd.read_csv(RESULTS / "drift_auc_comparison.csv")
    detector = pd.read_csv(RESULTS / "detector_robustness_cases.csv")
    temporal = pd.read_csv(RESULTS / "temporal_robustness_cases.csv")
    azimuth = pd.read_csv(RESULTS / "quadrupole_azimuth_sensitivity.csv")
    registration_figure(registration, auc)
    detector_figure(detector)
    temporal_figure(temporal)
    azimuth_figure(azimuth)
    print(f"Wrote four Phase 3A.3 figure sets to {FIGURES}")


if __name__ == "__main__":
    main()
