"""Publication figures and correlation analysis for Phase 3A.2."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.phase2.features import MODEL_FEATURES


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3a2"
FIGURES = RESULTS / "figures"
COLORS = {"sample": "#2A9D8F", "instrument": "#E76F51", "beam": "#457B9D"}
MECHANISM_COLORS = {
    "temview_focus_step": "#D55E00",
    "temview_astig_step": "#CC79A7",
    "drift": "#0072B2",
    "hot_pixel": "#E69F00",
    "gain_column": "#8C564B",
    "gain_step": "#009E73",
    "dose_linear": "#56B4E9",
    "dose_saturating": "#4C78A8",
    "negative": "#6B7280",
}

# Compact labels keep the 20 preserved Phase 2 measurements legible in the
# cross-phase correlation matrix.  Full machine-readable names remain in CSV.
PHASE2_SHORT_LABELS = {
    "stage_alignment_gain": "stage align. gain",
    "unlogged_shift_rms_px": "unlogged RMS shift",
    "registration_confidence_median": "reg. confidence",
    "registered_ncc_end": "registered NCC",
    "noise_corrected_change_end": "noise-corr. change",
    "structural_change_slope": "structural slope",
    "structural_change_monotonicity": "structural monotonicity",
    "change_abruptness": "change abruptness",
    "change_localization": "change localization",
    "detector_hot_log": "detector hot log",
    "detector_hot_excess_log": "hot excess log",
    "detector_column_log": "detector column log",
    "detector_column_excess_log": "column excess log",
    "fft_power_redistribution": "FFT redistribution",
    "fft_high_frequency_loss": "high-q loss",
    "fft_anisotropy_change": "anisotropy change",
    "fft_orientation_change_deg": "orientation change",
    "intensity_fractional_slope": "intensity slope",
    "contrast_fractional_slope": "contrast slope",
    "damage_rate_per_1000_eA2": "dose-corr. change",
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
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    for extension in ("png", "svg", "pdf"):
        fig.savefig(FIGURES / f"{name}.{extension}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def retained() -> list[str]:
    decisions = pd.read_csv(RESULTS / "feature_decisions.csv")
    return decisions.loc[decisions.recommendation.eq("retain"), "feature"].tolist()


def synthetic_response_figure(synthetic: pd.DataFrame, features: list[str]) -> None:
    mapping = {
        "ctf_radial_step_score": ["temview_focus_step", "negative"],
        "fourier_quadrupole_step": ["temview_astig_step", "temview_focus_step"],
        "unlogged_drift_velocity_evidence": ["drift", "negative"],
        "step_vs_dose_trajectory_evidence": ["temview_focus_step", "dose_linear", "dose_saturating"],
        "detector_coordinate_log_likelihood_ratio": ["hot_pixel", "gain_column", "negative"],
        "robust_global_gain_step": ["gain_step", "negative"],
    }
    labels = {
        "ctf_radial_step_score": "Radial spectral step",
        "fourier_quadrupole_step": "Complex quadrupole step",
        "unlogged_drift_velocity_evidence": "Coherent residual velocity (px s⁻¹)",
        "step_vs_dose_trajectory_evidence": "Step vs dose evidence",
        "detector_coordinate_log_likelihood_ratio": "Detector-coordinate evidence",
        "robust_global_gain_step": "Global gain step",
    }
    show = [feature for feature in features if feature in mapping]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), constrained_layout=True)
    validation = synthetic[synthetic.split.eq("validation")]
    for ax, feature in zip(axes.flat, show):
        for mechanism in mapping[feature]:
            group = validation[validation.mechanism.eq(mechanism)]
            if feature == "detector_coordinate_log_likelihood_ratio":
                group = group[group.stage_path.eq("moving")]
            if group.empty:
                continue
            stats = group.groupby("magnitude")[feature].agg(
                median="median", q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75)
            ).reset_index()
            span = float(stats.magnitude.max() - stats.magnitude.min())
            stats["x"] = (stats.magnitude - stats.magnitude.min()) / span if span > 0 else 0.0
            color = MECHANISM_COLORS[mechanism]
            ax.plot(stats.x, stats["median"], "o-", color=color, linewidth=1.8, label=mechanism.replace("_", " "))
            ax.fill_between(stats.x, stats.q1, stats.q3, color=color, alpha=0.16, linewidth=0)
        ax.axhline(0, color="#888888", linewidth=0.8)
        ax.set(title=labels[feature], xlabel="Normalized perturbation magnitude", ylabel="Feature value", xlim=(-0.05, 1.05))
        ax.legend(frameon=False)
    for ax in axes.flat[len(show) :]:
        ax.axis("off")
    fig.suptitle("Held-out synthetic perturbation response\nlines show medians; bands show interquartile ranges", fontweight="bold")
    save(fig, "synthetic_perturbation_response")


def validation_performance_figure(summary: pd.DataFrame, decisions: pd.DataFrame) -> None:
    merged = summary.merge(decisions[["feature", "recommendation", "priority"]], on="feature")
    merged = merged.sort_values("priority", ascending=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True, sharey=True)
    colors = ["#2A9D8F" if value == "retain" else "#9CA3AF" for value in merged.recommendation]
    ax1.barh(merged.feature, merged.validation_auc, color=colors)
    ax1.axvline(0.5, color="#777777", linewidth=1)
    ax1.set(xlim=(0, 1), xlabel="Held-out ROC AUC", title="Mechanism discrimination")
    for index, value in enumerate(merged.validation_auc):
        ax1.text(min(value + 0.015, 0.94), index, f"{value:.2f}", va="center", fontsize=8)
    rho = merged.magnitude_spearman.fillna(0)
    ax2.barh(merged.feature, rho, color=colors)
    ax2.axvline(0, color="#777777", linewidth=1)
    ax2.set(xlim=(-1, 1), xlabel="Spearman response to magnitude", title="Magnitude sensitivity")
    fig.suptitle("Synthetic validation of candidate physical measurements", fontweight="bold")
    save(fig, "synthetic_validation_performance")


def development_distribution_figure(dev: pd.DataFrame, features: list[str]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.3), constrained_layout=True)
    rng = np.random.default_rng(123)
    for ax, feature in zip(axes.flat, features):
        groups = [dev.loc[dev.origin.eq(origin), feature].astype(float).to_numpy() for origin in COLORS]
        positions = np.arange(3)
        box = ax.boxplot(groups, positions=positions, widths=0.55, patch_artist=True, showfliers=False)
        for patch, origin in zip(box["boxes"], COLORS):
            patch.set_facecolor(COLORS[origin])
            patch.set_alpha(0.28)
            patch.set_edgecolor(COLORS[origin])
        for pos, origin, values in zip(positions, COLORS, groups):
            jitter = rng.normal(0, 0.055, size=len(values))
            ax.scatter(pos + jitter, values, s=20, color=COLORS[origin], alpha=0.82, edgecolors="white", linewidths=0.35)
        ax.set_xticks(positions, list(COLORS))
        ax.set_title(feature.replace("_", " "))
        ax.set_ylabel("Feature value")
    for ax in axes.flat[len(features) :]:
        ax.axis("off")
    fig.suptitle("Development-only feature distributions by known origin\nexploratory; not independent validation", fontweight="bold")
    save(fig, "development_feature_distributions")


def instrument_trajectory_figure(traces: pd.DataFrame) -> None:
    instrument = traces[traces.origin.eq("instrument")].copy()
    cases = sorted(instrument.case.unique())
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 9), constrained_layout=True, sharex=True)
    measures = [
        ("radial_pc", "Radial spectral coordinate"),
        ("quadrupole_magnitude", "Quadrupole magnitude"),
        ("structural_change", "Noise-corrected structural change"),
    ]
    palette = plt.cm.tab10(np.linspace(0, 1, len(cases)))
    for ax, (measure, label) in zip(axes, measures):
        for color, case in zip(palette, cases):
            rows = instrument[instrument.case.eq(case)]
            values = rows[measure].astype(float).to_numpy()
            if measure == "radial_pc":
                values = values - values[0]
            ax.plot(rows.frame, values, "o-", color=color, linewidth=1.4, label=case)
        ax.set_ylabel(label)
        ax.axhline(0, color="#888888", linewidth=0.7)
    axes[-1].set(xlabel="Frame", xticks=np.arange(1, 6))
    axes[0].legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    fig.suptitle("Five-frame trajectories for all labeled instrument cases", fontweight="bold")
    save(fig, "instrument_case_trajectories")


def correlation_outputs(exchange: pd.DataFrame, features: list[str]) -> None:
    numeric = MODEL_FEATURES + features
    corr = exchange[numeric].corr(method="spearman")
    corr.to_csv(RESULTS / "feature_correlation_spearman.csv")
    cross = corr.loc[features, MODEL_FEATURES]
    closest = []
    for feature in features:
        values = cross.loc[feature].abs().sort_values(ascending=False)
        closest.append(
            {
                "phase3a_feature": feature,
                "closest_phase2_feature": values.index[0],
                "absolute_spearman": float(values.iloc[0]),
                "signed_spearman": float(cross.loc[feature, values.index[0]]),
            }
        )
    pd.DataFrame(closest).to_csv(RESULTS / "feature_redundancy_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(13, max(4.5, 0.55 * len(features) + 2)), constrained_layout=True)
    image = ax.imshow(cross.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(
        np.arange(len(MODEL_FEATURES)),
        [PHASE2_SHORT_LABELS.get(name, name.replace("_", " ")) for name in MODEL_FEATURES],
        rotation=58,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_yticks(np.arange(len(features)), [name.replace("_", " ") for name in features])
    ax.set_title("Spearman correlation: retained Phase 3A versus preserved Phase 2 features")
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="Spearman correlation")
    save(fig, "feature_correlation_with_phase2")


def specimen_comparison_figure(dev: pd.DataFrame, features: list[str]) -> None:
    rows = []
    for feature in features:
        values = dev[feature].astype(float)
        med = float(values.median())
        mad = float((values - med).abs().median())
        scale = max(1.4826 * mad, 1e-9)
        for _, row in dev.iterrows():
            rows.append({"feature": feature, "specimen": row.specimen, "value": (float(row[feature]) - med) / scale})
    table = pd.DataFrame(rows).pivot_table(index="feature", columns="specimen", values="value", aggfunc="median")
    fig, ax = plt.subplots(figsize=(9, max(4.3, 0.6 * len(features) + 1.8)), constrained_layout=True)
    image = ax.imshow(table.clip(-3, 3), cmap="coolwarm", vmin=-3, vmax=3, aspect="auto")
    ax.set_xticks(np.arange(len(table.columns)), table.columns)
    ax.set_yticks(np.arange(len(table.index)), [name.replace("_", " ") for name in table.index])
    ax.set_title("Median retained-feature level by specimen\nrobustly scaled across 30 development cases")
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02, label="Robust z-score")
    save(fig, "feature_comparison_by_specimen")


def main() -> None:
    configure()
    FIGURES.mkdir(parents=True, exist_ok=True)
    synthetic = pd.read_csv(RESULTS / "synthetic_validation_cases.csv")
    summary = pd.read_csv(RESULTS / "synthetic_validation_summary.csv")
    decisions = pd.read_csv(RESULTS / "feature_decisions.csv")
    dev = pd.read_csv(RESULTS / "development_feature_diagnostics.csv")
    traces = pd.read_csv(RESULTS / "development_temporal_traces.csv")
    exchange = pd.read_csv(RESULTS / "development_features_phase3a2.csv")
    features = retained()
    synthetic_response_figure(synthetic, features)
    validation_performance_figure(summary, decisions)
    development_distribution_figure(dev, features)
    instrument_trajectory_figure(traces)
    correlation_outputs(exchange, features)
    specimen_comparison_figure(dev, features)
    print(f"Wrote six Phase 3A.2 figure sets to {FIGURES}")


if __name__ == "__main__":
    main()
