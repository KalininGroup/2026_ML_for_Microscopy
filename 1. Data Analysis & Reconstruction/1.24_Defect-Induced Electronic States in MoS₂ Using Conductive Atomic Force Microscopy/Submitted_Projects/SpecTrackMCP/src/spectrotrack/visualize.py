"""Publication-grade 300-DPI diagnostic visualization suite for SpectroTrack-MCP."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

from . import DatasetCube
from .detect_track import DetectedDefect
from .midgap import MidGapAnalysis
from .spectroscopy import DefectSpectrum


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)


FLAG_COLORS = {
    "RELIABLE": "#2ca02c",
    "WEAK_SIGNAL": "#f0ad4e",
    "INDISTINGUISHABLE_BLIND": "#7f7f7f",
    "SATURATED_CLIPPED": "#d62728",
    "UNRELIABLE_ARTIFACT": "#9467bd",
}

FLAG_NUM = {
    "RELIABLE": 4,
    "WEAK_SIGNAL": 3,
    "INDISTINGUISHABLE_BLIND": 2,
    "SATURATED_CLIPPED": 1,
    "UNRELIABLE_ARTIFACT": 0,
}


def plot_drift_diagnostics(
    cube: DatasetCube,
    out_path: Path,
    current_only_drift: Optional[np.ndarray] = None,
    true_drift: Optional[np.ndarray] = None,
) -> None:
    """Figure 1: Multi-channel pose-graph drift trajectory, Trace/Retrace check, and ablation."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    idx = np.arange(len(cube.biases_v))

    # Panel A: Y/X drift trajectory (nm)
    ax = axes[0]
    px_to_nm = cube.pixel_size_nm
    ax.plot(idx, cube.drift_px[:, 0] * px_to_nm, label="Multi-Ch PoseGraph Y", color="#1f77b4", lw=2)
    ax.plot(idx, cube.drift_px[:, 1] * px_to_nm, label="Multi-Ch PoseGraph X", color="#ff7f0e", lw=2)
    if true_drift is not None:
        ax.plot(idx, true_drift[:, 0] * px_to_nm, "--", color="#1f77b4", alpha=0.65, lw=1.3, label="Ground Truth Y")
        ax.plot(idx, true_drift[:, 1] * px_to_nm, "--", color="#ff7f0e", alpha=0.65, lw=1.3, label="Ground Truth X")
    if current_only_drift is not None:
        ax.plot(idx, current_only_drift[:, 0] * px_to_nm, ":", color="#d62728", alpha=0.8, lw=1.4, label="Current-Only Y (ablation)")
    ax.set_xlabel("Scan Index (Bias Sweep Order)")
    ax.set_ylabel("Estimated Drift (nm)")
    ax.set_title(f"{cube.name}: Spatial Drift Trajectory")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)

    # Panel B: Trace-Retrace correlation & shift magnitude
    ax = axes[1]
    tr_mag = np.hypot(cube.tr_shifts_px[:, 0], cube.tr_shifts_px[:, 1]) * px_to_nm
    ax.plot(cube.biases_v, cube.tr_corrs, "o-", ms=3, color="#2ca02c", label="Post-Align T/R Corr")
    ax.set_xlabel("Applied Sample Bias (V)")
    ax.set_ylabel("Trace–Retrace ZSensor Corr", color="#2ca02c")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(cube.biases_v, tr_mag, "s--", ms=2.5, color="#9467bd", alpha=0.75, label="T/R Shift (nm)")
    ax2.set_ylabel("Trace–Retrace Shift (nm)", color="#9467bd")
    ax.set_title("Per-Scan Trace↔Retrace Registration")

    # Panel C: Median aligned ZSensor topography with valid FOV overlay
    ax = axes[2]
    z_med_pm = np.median(0.5 * (cube.zsensor_trace + cube.zsensor_retrace), axis=0) * 1e12
    vmin, vmax = np.percentile(z_med_pm[cube.valid_fov_mask], [2, 98])
    im = ax.imshow(z_med_pm, cmap="cividis", vmin=vmin, vmax=vmax, extent=[0, cube.scan_size_nm, cube.scan_size_nm, 0])
    plt.colorbar(im, ax=ax, label="ZSensor (pm)", fraction=0.046)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")
    ax.set_title("Globally Aligned Median ZSensor")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_defect_discovery_and_flags(
    cube: DatasetCube,
    salience: np.ndarray,
    defects: List[DetectedDefect],
    out_path: Path,
) -> None:
    """Figure 2: Multi-bias salience map, defect footprints + annuli, and bias reliability heatmap."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # Panel A: Multi-bias salience map with discovered defects
    ax = axes[0]
    im = ax.imshow(salience, cmap="magma", extent=[0, cube.scan_size_nm, cube.scan_size_nm, 0])
    plt.colorbar(im, ax=ax, label="Multi-Bias Coherence SNR", fraction=0.046)
    for d in defects:
        cy, cx = d.centroid_yx_nm
        circ = patches.Circle((cx, cy), d.radius_nm, fill=False, ec="#00ffcc", lw=2.0)
        ax.add_patch(circ)
        ax.text(cx, cy - d.radius_nm - 0.03 * cube.scan_size_nm, d.defect_id, color="#00ffcc", ha="center", fontweight="bold")
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")
    ax.set_title(f"{cube.name}: Blind Defect Discovery ({len(defects)} found)")

    # Panel B: Canonical masks + annular background rings
    ax = axes[1]
    overlay = np.zeros((*salience.shape, 3), dtype=np.float32)
    z_med = np.median(0.5 * (cube.zsensor_trace + cube.zsensor_retrace), axis=0)
    z_norm = np.clip((z_med - np.percentile(z_med, 5)) / (np.percentile(z_med, 95) - np.percentile(z_med, 5) + 1e-18), 0, 1)
    overlay[..., 0] = z_norm * 0.75
    overlay[..., 1] = z_norm * 0.75
    overlay[..., 2] = z_norm * 0.75
    for d in defects:
        overlay[d.annulus_mask] = [0.25, 0.55, 0.90]
        overlay[d.mask] = [0.95, 0.25, 0.20]
    ax.imshow(overlay, extent=[0, cube.scan_size_nm, cube.scan_size_nm, 0])
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")
    ax.set_title("Defect Cores (Red) & Local Background Rings (Blue)")

    # Panel C: Per-defect reliability & blind-range timeline across -2V .. +2V
    ax = axes[2]
    if defects:
        unique_b = np.sort(np.unique(np.round(cube.biases_v, 3)))
        y_ticks = []
        for row_i, d in enumerate(defects):
            df = d.tracking_table
            y_ticks.append(d.defect_id)
            for b in unique_b:
                sub = df[np.abs(df["bias_v"] - b) < 1e-3]
                flags = sub["reliability_flag"].tolist()
                if "SATURATED_CLIPPED" in flags:
                    fl = "SATURATED_CLIPPED"
                elif "UNRELIABLE_ARTIFACT" in flags:
                    fl = "UNRELIABLE_ARTIFACT"
                elif "RELIABLE" in flags:
                    fl = "RELIABLE"
                elif "WEAK_SIGNAL" in flags:
                    fl = "WEAK_SIGNAL"
                else:
                    fl = "INDISTINGUISHABLE_BLIND"
                ax.barh(row_i, width=0.095, left=b - 0.0475, height=0.62, color=FLAG_COLORS[fl], edgecolor="none")
        ax.set_yticks(range(len(defects)))
        ax.set_yticklabels(y_ticks)
        handles = [patches.Patch(color=c, label=k.replace("_", " ").title()) for k, c in FLAG_COLORS.items()]
        ax.legend(handles=handles, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.set_xlabel("Applied Sample Bias (V)")
    ax.set_title("Cross-Bias Tracking Reliability & Blind Ranges")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_defect_spectroscopy_and_midgap(
    dataset_name: str,
    spec: DefectSpectrum,
    midgap: MidGapAnalysis,
    out_path: Path,
    opp_spec: Optional[DefectSpectrum] = None,
) -> None:
    """Figure 3: Defect vs. background I-V, GP dI/dV with 95% CI, Feenstra LDOS, and mid-gap bands."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    v = spec.bias_grid_v

    # Helper to shade empirical bandgap and detected mid-gap intervals
    def _shade_bands(ax):
        ax.axvspan(midgap.v_vbm_v, midgap.v_cbm_v, color="#e6f2ff", alpha=0.45, label=f"Empirical Gap [{midgap.v_vbm_v:+.2f}, {midgap.v_cbm_v:+.2f}] V")
        for idx_s, st in enumerate(midgap.states):
            ax.axvspan(st.v_start_v, st.v_end_v, color="#ff9800", alpha=0.28, label=f"Mid-Gap {st.v_peak_v:+.2f} V (Z={st.z_score:.1f})" if idx_s < 2 else None)

    # Panel A: I-V curve (nA) with repeat-scan errorbars and optional opposite-sweep hysteresis
    ax = axes[0]
    _shade_bands(ax)
    ax.errorbar(spec.raw_biases_v, spec.i_def_mean_a * 1e9, yerr=spec.i_def_std_a * 1e9, fmt="o", ms=3, color="#d62728", alpha=0.65, label="Defect Raw ± σ")
    ax.plot(v, spec.gp_i_def_a * 1e9, color="#d62728", lw=2.0, label="Defect GP Mean")
    ax.fill_between(v, (spec.gp_i_def_a - 1.96 * spec.gp_i_def_std_a) * 1e9, (spec.gp_i_def_a + 1.96 * spec.gp_i_def_std_a) * 1e9, color="#d62728", alpha=0.18)
    ax.plot(v, spec.gp_i_bg_a * 1e9, color="#1f77b4", lw=1.8, ls="--", label="Local Background GP")
    if opp_spec is not None:
        ax.plot(opp_spec.bias_grid_v, opp_spec.gp_i_def_a * 1e9, color="#2ca02c", lw=1.5, ls=":", label="Opposite Sweep GP")
    sat_pts = spec.sat_fraction >= 0.15
    if np.any(sat_pts):
        ax.scatter(spec.raw_biases_v[sat_pts], spec.i_def_mean_a[sat_pts] * 1e9, marker="x", s=45, color="black", zorder=5, label="Saturated (Excluded)")
    ax.set_xlabel("Sample Bias (V)")
    ax.set_ylabel("Current (nA)")
    ax.set_title(f"{dataset_name} {spec.defect_id}: I–V Spectroscopy")
    ax.legend(fontsize=7.5, loc="best")
    ax.grid(alpha=0.25)

    # Panel B: Exact Analytical GP dI/dV (nS) + 95% confidence interval
    ax = axes[1]
    _shade_bands(ax)
    ax.plot(v, spec.gp_didv_def_s * 1e9, color="#d62728", lw=2.0, label="Defect GP dI/dV")
    ax.fill_between(v, (spec.gp_didv_def_s - 1.96 * spec.gp_didv_def_std_s) * 1e9, (spec.gp_didv_def_s + 1.96 * spec.gp_didv_def_std_s) * 1e9, color="#d62728", alpha=0.2)
    ax.plot(v, spec.gp_didv_bg_s * 1e9, color="#1f77b4", lw=1.8, ls="--", label="Background GP dI/dV")
    ax.plot(spec.raw_biases_v, spec.savgol_didv_def_s * 1e9, color="#555555", lw=1.0, alpha=0.6, ls="-.", label="Savitzky-Golay Baseline")
    ax.set_xlabel("Sample Bias (V)")
    ax.set_ylabel("dI/dV (nS)")
    ax.set_title("Heteroscedastic GP dI/dV ± 95% CI")
    ax.legend(fontsize=7.5, loc="best")
    ax.grid(alpha=0.25)

    # Panel C: Excess Conductance Z-Score & Feenstra NDOS
    ax = axes[2]
    _shade_bands(ax)
    ax.plot(v, midgap.z_excess_grid, color="#9467bd", lw=2.0, label="Excess dI/dV Z-Score")
    ax.axhline(2.5, color="#d62728", ls="--", lw=1.2, label="Detection Threshold (Z=2.5)")
    ax.set_xlabel("Sample Bias (V)")
    ax.set_ylabel("Statistical Excess Z-Score", color="#9467bd")
    ax2 = ax.twinx()
    ax2.plot(v, spec.feenstra_def - spec.feenstra_bg, color="#17becf", lw=1.5, alpha=0.8, label="Δ Feenstra NDOS")
    ax2.set_ylabel("Δ Feenstra NDOS (a.u.)", color="#17becf")
    ax.set_title("Mid-Gap Electronic State Detection")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_multimodal_classification(
    classified_df: pd.DataFrame,
    sim_matrix: np.ndarray,
    out_path: Path,
) -> None:
    """Figure 4: Multimodal PCA embedding + similarity heatmap across all discovered defects."""
    if classified_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panel A: PCA 2D scatter colored by unsupervised cluster_id
    ax = axes[0]
    clusters = sorted(classified_df["cluster_id"].unique())
    cmap = plt.get_cmap("tab10")
    for ci, cid in enumerate(clusters):
        sub = classified_df[classified_df["cluster_id"] == cid]
        ax.scatter(sub["pca_1"], sub["pca_2"], s=110, color=cmap(ci % 10), label=f"Cluster {cid}", edgecolor="black", lw=0.8)
        for _, row in sub.iterrows():
            ax.annotate(row["uid"], (row["pca_1"], row["pca_2"]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Multimodal PC1 (Topography + Spectroscopy)")
    ax.set_ylabel("Multimodal PC2")
    ax.set_title("Unsupervised Multimodal Defect Clustering")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel B: Fused similarity matrix
    ax = axes[1]
    im = ax.imshow(sim_matrix, cmap="viridis", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, label="Fused Multimodal Similarity", fraction=0.046)
    uids = classified_df["uid"].tolist()
    ax.set_xticks(range(len(uids)))
    ax.set_yticks(range(len(uids)))
    ax.set_xticklabels(uids, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(uids, fontsize=8)
    ax.set_title("Cross-Defect & Cross-Sweep Similarity Matrix")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_dt_stress_test(stress_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 5: Official DTMicroscope AFM artefact robustness stress-test summary."""
    if stress_df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    regimes = stress_df["regime"].tolist()
    x = np.arange(len(regimes))
    fam_colors = {
        "none": "#2ca02c",
        "real_tip": "#1f77b4",
        "tip_doubling": "#ff7f0e",
        "real_PID": "#d62728",
    }
    bar_colors = [fam_colors.get(f, "#7f7f7f") for f in stress_df["artefact_family"]]

    # Panel A: Defect Detection F1 & Recall
    ax = axes[0]
    ax.bar(x, stress_df["f1"].fillna(0.0), color=bar_colors, alpha=0.85, edgecolor="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Blind Detection F1 Score")
    ax.set_title("Detection Robustness vs. DTMicroscope Artefacts")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: I-V and dI/dV Spectroscopy Correlation vs. Clean Reference
    ax = axes[1]
    w = 0.36
    ax.bar(x - w / 2, stress_df["mean_iv_corr"].fillna(0.0), width=w, color="#1f77b4", label="GP I–V Corr", edgecolor="black", lw=0.5)
    ax.bar(x + w / 2, stress_df["mean_didv_corr"].fillna(0.0), width=w, color="#9467bd", label="GP dI/dV Corr", edgecolor="black", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Pearson Correlation vs. Clean")
    ax.set_title("Spectroscopy Preservation Under Tip/PID Flaws")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Centroid Localization Shift (nm) & Mid-Gap Shift (mV)
    ax = axes[2]
    ax.plot(x, stress_df["mean_centroid_shift_nm"].fillna(np.nan), "o-", color="#2ca02c", lw=2.0, label="Centroid Shift (nm)")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Centroid Shift (nm)", color="#2ca02c")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(x, stress_df["midgap_peak_shift_mV"].fillna(np.nan), "s--", color="#d62728", lw=1.8, label="Mid-Gap Shift (mV)")
    ax2.set_ylabel("Mid-Gap Peak Shift (mV)", color="#d62728")
    ax.set_title("Localization & Mid-Gap Stability")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_autonomous_active_sweep(result, out_path: Path) -> None:
    """Figure 6: Autonomous GP-Uncertainty Active Bias-Sweep Agent vs. Uniform & Random baselines."""
    df = result.budget_curve
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    # Panel A: I-V RMSE vs. Acquisition Budget K
    ax = axes[0]
    ax.plot(df["budget_k"], df["active_iv_rmse_nA"], "o-", color="#d62728", lw=2.4, ms=6, label="Active GP Agent (Ours)")
    ax.plot(df["budget_k"], df["uniform_iv_rmse_nA"], "s--", color="#1f77b4", lw=1.8, ms=5, label="Uniform Bias Grid")
    ax.plot(df["budget_k"], df["random_iv_rmse_nA"], "^:", color="#7f7f7f", lw=1.6, ms=5, label="Random Sampling (8 seeds)")
    ax.axvline(12, color="#2ca02c", ls="--", alpha=0.65, lw=1.2, label="12/41 Biases (71% Time Saved)")
    ax.set_xlabel("Number of Acquired Biases (out of 41)")
    ax.set_ylabel("GP I–V RMSE vs. Full Sweep (nA)")
    ax.set_title(f"{result.dataset_name}: Sample Efficiency (I–V RMSE)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)

    # Panel B: dI/dV Correlation & Mid-Gap Error vs. Budget K
    ax = axes[1]
    ax.plot(df["budget_k"], df["active_didv_corr"], "o-", color="#d62728", lw=2.4, ms=6, label="Active GP dI/dV Corr")
    ax.plot(df["budget_k"], df["uniform_didv_corr"], "s--", color="#1f77b4", lw=1.8, ms=5, label="Uniform dI/dV Corr")
    ax.plot(df["budget_k"], df["random_didv_corr"], "^:", color="#7f7f7f", lw=1.6, ms=5, label="Random dI/dV Corr")
    ax.axhline(0.95, color="#2ca02c", ls=":", lw=1.2, label="0.95 Fidelity Target")
    ax.set_xlabel("Number of Acquired Biases (out of 41)")
    ax.set_ylabel("GP dI/dV Correlation vs. Full Sweep")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Conductance (dI/dV) Recovery vs. Budget")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel C: Visual overlay at K=12 biases on primary defect D1
    ax = axes[2]
    if result.full_spectra and result.active_spectra_at_12:
        did = next(iter(result.full_spectra.keys()))
        fsp = result.full_spectra[did]
        asp = result.active_spectra_at_12[did]
        ax.plot(fsp.bias_grid_v, fsp.gp_i_def_a * 1e9, color="#1f77b4", lw=2.2, label="Full 41-Bias Reference GP")
        ax.plot(asp.bias_grid_v, asp.gp_i_def_a * 1e9, "--", color="#d62728", lw=2.0, label="Active Agent (12/41 Biases)")
        ax.fill_between(
            asp.bias_grid_v,
            (asp.gp_i_def_a - 1.96 * asp.gp_i_def_std_a) * 1e9,
            (asp.gp_i_def_a + 1.96 * asp.gp_i_def_std_a) * 1e9,
            color="#d62728",
            alpha=0.18,
        )
        # Mark the exact 12 biases autonomously chosen by the agent!
        chosen_12 = result.chosen_biases_v[:12]
        y_12 = np.interp(chosen_12, asp.bias_grid_v, asp.gp_i_def_a * 1e9)
        ax.scatter(chosen_12, y_12, color="black", s=38, zorder=6, label="12 Autonomously Selected Biases")
        ax.set_xlabel("Sample Bias (V)")
        ax.set_ylabel("Defect Current (nA)")
        ax.set_title(f"{result.dataset_name} {did}: 12-Bias Active Replay ({result.scan_time_saved_pct:.0f}% Saved)")
        ax.legend(fontsize=7.5, loc="best")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_valency_keyword_trends(audit_trail: Dict, out_path: Path) -> None:
    """Figure 7: Live publication trends retrieved from Valency MCP get_keyword_trends."""
    trends = audit_trail.get("multi_tool_chain", {}).get("keyword_trends", {})
    if not trends:
        return
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    plotted = False
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for idx, (kw, payload) in enumerate(trends.items()):
        if not isinstance(payload, dict):
            continue
        series = payload.get("trends") or payload.get("data") or payload.get("series") or payload.get("bins") or []
        if isinstance(series, dict):
            xs = sorted(series.keys())
            ys = [series[k] for k in xs]
        elif isinstance(series, list) and series and isinstance(series[0], dict):
            xs = [str(pt.get("period") or pt.get("date") or pt.get("year") or i) for i, pt in enumerate(series)]
            ys = [int(pt.get("count", pt.get("papers", 0))) for pt in series]
        else:
            continue
        if xs and ys:
            ax.plot(xs, ys, "o-", lw=2.2, ms=5, color=colors[idx % len(colors)], label=f'Valency Query: "{kw}"')
            plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Publication Year")
    ax.set_ylabel("Indexed Scientific Papers / Year")
    ax.set_title("Live Valency MCP Literature Trend (2015–2026)")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
