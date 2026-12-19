"""Publication-quality figure generation for Challenge 1.14.

Standards: white background, Times New Roman Bold typography, four-sided frames,
consistent panel labels, physical units, PNG/TIFF at 600 dpi, vector PDF/SVG,
plot-ready CSV source data for every figure.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT_DEFAULT = Path(__file__).resolve().parents[2]

METHOD_ORDER = ["linear", "pchip", "cubic", "pca"]
METHOD_LABEL = {"linear": "Linear", "pchip": "PCHIP", "cubic": "Cubic spline", "pca": "Low-rank PCA"}
METHOD_COLOR = {"linear": "#6B6B6B", "pchip": "#D55E00", "cubic": "#009E73", "pca": "#0072B2"}
METHOD_MARKER = {"linear": "o", "pchip": "s", "cubic": "^", "pca": "D"}
MASK_LABEL = {"uniform": "Uniform", "importance": "Training-derived importance"}
MASK_LS = {"uniform": "-", "importance": "--"}
FONT = "Times New Roman"


def _select_font() -> dict:
    try:
        path = font_manager.findfont(font_manager.FontProperties(family=FONT, weight="bold"), fallback_to_default=False)
        return {"requested": FONT, "resolved": path, "is_times_new_roman": "times" in path.lower()}
    except Exception:
        return {"requested": FONT, "resolved": "(fallback serif)", "is_times_new_roman": False}


def setup_style() -> dict:
    font_info = _select_font()
    serif = [FONT] if font_info["is_times_new_roman"] else ["DejaVu Serif"]
    plt.rcParams.update({
        "font.family": "serif", "font.serif": serif,
        "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": "black", "axes.linewidth": 1.15,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.width": 1.05, "ytick.major.width": 1.05,
        "xtick.minor.width": 0.8, "ytick.minor.width": 0.8,
        "xtick.major.size": 4.0, "ytick.major.size": 4.0,
        "xtick.labelsize": 9.0, "ytick.labelsize": 9.0,
        "axes.labelsize": 10.5, "axes.titlesize": 10.5,
        "legend.fontsize": 8.2, "legend.frameon": False,
        "mathtext.fontset": "stix", "mathtext.default": "bf",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.07,
    })
    return font_info


def _bold_ticks(ax) -> None:
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
        lab.set_fontfamily(plt.rcParams["font.serif"][0])


def _frame(ax) -> None:
    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_linewidth(1.15)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    _bold_ticks(ax)


def _panel(ax, label: str, x: float = -0.12, y: float = 1.045, size: float = 12.0) -> None:
    ax.text(x, y, f"({label})", transform=ax.transAxes, fontsize=size, fontweight="bold",
            fontfamily=FONT, va="bottom", ha="left", clip_on=False)


def _legend(ax, **kwargs):
    leg = ax.legend(prop={"family": FONT, "weight": "bold", "size": kwargs.pop("fontsize", 8.0)},
                    frameon=False, **kwargs)
    return leg


def save_figure(fig, stem: str, fig_dir: Path, dpi: int = 600) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ["png", "tiff", "pdf", "svg"]:
        p = fig_dir / f"{stem}.{ext}"
        kwargs = dict(facecolor="white", edgecolor="none", bbox_inches="tight", pad_inches=0.07)
        if ext == "png":
            fig.savefig(p, dpi=dpi, format="png", **kwargs)
        elif ext == "tiff":
            fig.savefig(p, dpi=dpi, format="tiff", pil_kwargs={"compression": "tiff_lzw"}, **kwargs)
        elif ext == "pdf":
            fig.savefig(p, format="pdf", dpi=dpi, **kwargs)
        elif ext == "svg":
            fig.savefig(p, format="svg", dpi=dpi, **kwargs)
        paths.append(p)
    plt.close(fig)
    return paths


def _box(ax, x, y, w, h, title, body, fc="#EEF4FB", ec="#1F4E79", title_size=10.0, body_size=8.6):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                           linewidth=1.2, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=title_size,
            fontweight="bold", fontfamily=FONT, color="#10263B", zorder=3)
    ax.text(x + w / 2, y + h - 0.42, body, ha="center", va="top", fontsize=body_size,
            fontweight="bold", fontfamily=FONT, color="#111111", zorder=3, linespacing=1.25)


def _arrow(ax, x1, y1, x2, y2, color="#333333", lw=1.4, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                                 linewidth=lw, color=color, zorder=4,
                                 connectionstyle=f"arc3,rad={rad}"))


# ---------------------------------------------------------------------------------------
# Figure 1 — methodology (schematic diagram; no experimental data)
# ---------------------------------------------------------------------------------------
def fig01_methodology(fig_dir: Path):
    fig = plt.figure(figsize=(13.4, 7.6))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 13.4); ax.set_ylim(0, 7.6); ax.axis("off")
    # (a) Input & calibration
    _box(ax, 0.15, 4.35, 3.05, 2.95, "(a)  Input and calibration",
         "Nanosurf NHF 2.6\nWaveMode NMA force maps\n(256×256 or 512×512 curves)\n\nPer-period curve: 166–612 samples\nApproach / retract split at\nclosest approach (turn sample)")
    _box(ax, 3.55, 4.35, 3.05, 2.95, "Calibrated interaction force",
         "F(t) = interaction(t) × S_def × k\n\ninteraction [V] (deflection minus\nfree wave, amplitude-corrected)\nS_def [m/V]  |  k [N/m]\n\nReported in nN; both scan directions")
    _arrow(ax, 3.22, 5.82, 3.52, 5.82)
    # (b) Grouped evaluation + sampling
    _box(ax, 6.95, 4.35, 3.05, 2.95, "(b)  Grouped split and sampling",
         "Force map divided into 4 row bands\n→ held-out band never used for fitting\n→ training bands only for PCA,\n    scaling, masks and validation\n\nMasks: uniform grid vs training-\nderived importance (pivoted QR\non PCA basis U, endpoints kept)")
    _arrow(ax, 6.63, 5.82, 6.92, 5.82)
    _box(ax, 10.25, 4.35, 3.0, 2.95, "(c)  Reconstruction models",
         "Linear interpolation\nPCHIP (shape-preserving)\nNatural cubic spline\nLow-rank ridge PCA:\n  μ + U a,  a fitted to retained\n  samples only")
    _arrow(ax, 10.03, 5.82, 10.22, 5.82)
    # bottom row: evaluation metrics + output summary
    _box(ax, 0.15, 0.25, 4.2, 3.55, "(d)  Curve and physical metrics",
         "Curve error: RMSE, MAE, nRMSE, R²\n\nPhysical measurements (same definition\nfor original and reconstruction):\n• Peak repulsive force on approach\n• Adhesion magnitude on retract\n\nPaired wins on identical test curves")
    _box(ax, 4.65, 0.25, 4.2, 3.55, "(e)  Data size and provenance",
         "Retained payload bytes =\ncurves × retained samples × 2 bytes\n(plus small PCA model overhead)\n\nAll 9 official NHF files (4.948 GB)\nare inventoried; evaluated files,\nconfiguration and SHA-256 are\nrecorded in results metadata")
    _box(ax, 9.15, 0.25, 4.10, 3.55, "(f)  Evidence generated",
         "Fig. 2  original vs reconstructed curves\nFig. 3  error vs retained fraction\nFig. 4  data reduction vs physical\n         measurement accuracy\nFig. 5  baseline and mask comparisons\nFig. 6  representative failure cases")
    _arrow(ax, 1.65, 4.31, 1.65, 3.84, rad=0.0)
    _arrow(ax, 5.0, 4.31, 5.0, 3.84, rad=0.0)
    _arrow(ax, 11.75, 4.31, 11.75, 3.84, rad=0.0)
    # schematic band grid in panel b lower-left? add inside box body is text only; add small schematic below title? keep clean
    # note
    ax.text(6.7, 0.08, "Schematic of the protocol; shapes and colours are not data.", ha="center", va="bottom",
            fontsize=7.8, fontweight="bold", fontfamily=FONT, color="#444444")
    return save_figure(fig, "Fig01_methodology", fig_dir)


# ---------------------------------------------------------------------------------------
# Loaders for representative curve (Fig. 2) and failure curves (Fig. 6)
# ---------------------------------------------------------------------------------------
def _reconstruct_rep_curve(ROOT: Path, out_dir: Path, config: dict, frac_target: float, strategy: str, curve_idx: int):
    """Rebuild a held-out F01 Forward fold-0 test curve using the saved protocol (deterministic)."""
    import sys
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from afm_nhf_io import open_nma
    from force_recon.data import band_ranges, discover_files, read_force_blocks, sample_chunk_ranges, split_train_validation
    from force_recon.models import fit_pca, reconstruct
    from force_recon.sampling import retained_count

    files = discover_files(config["data_dir"], ROOT.parent / "execution-tracking")
    p = files[0]
    with open_nma(p) as f:
        m = f.meta; S = m.samples; ny, nx = m.shape; turn = m.turn_index
        bands = band_ranges(ny, nx, int(config["n_bands"])); chunk = int(config["chunk_size"])
        allc = sample_chunk_ranges(bands[1:], (int(config["n_train_model"]) + int(config["n_train_val"])) // chunk, chunk)
        mc, vc = split_train_validation(allc, int(config["n_train_val"]) // chunk)
        Xmod, _ = read_force_blocks(f, mc, "Forward")
        tc = sample_chunk_ranges([bands[0]], int(config["n_test_per_fold"]) // chunk, chunk)
        Xtest, test_idx = read_force_blocks(f, tc, "Forward")
        model = fit_pca(Xmod, int(config.get("pca_max_components", 16)))
        hyper = pd.read_csv(out_dir / "pca_hyperparameters.csv")
        h = hyper[(hyper["file_id"] == "F01") & (hyper["direction"] == "Forward") & (hyper["fold"] == 0) &
                  (np.isclose(hyper["fraction_target"], frac_target)) & (hyper["sampling"] == strategy)]
        if len(h) == 0:
            h = hyper[(hyper["file_id"] == "F01") & (hyper["direction"] == "Forward") & (hyper["fold"] == 0) &
                      (np.isclose(hyper["fraction_target"], frac_target)) & (hyper["sampling"] == strategy)]
        h = h.iloc[0]
        mask = np.array([int(x) for x in str(h["mask_indices"]).split(";")], dtype=int)
        orig = Xtest[curve_idx:curve_idx + 1]
        preds = {
            "linear": reconstruct("linear", orig, mask, model),
            "pchip": reconstruct("pchip", orig, mask, model),
            "cubic": reconstruct("cubic", orig, mask, model),
            "pca": reconstruct("pca", orig, mask, model, int(h["rank"]), float(h["ridge"])),
        }
        return {"S": S, "turn": turn, "time_us": np.arange(S) / m.sampling_rate_hz * 1e6,
                "z_nm": f._z * 1e9, "orig": orig[0], "preds": {k: v[0] for k, v in preds.items()}, "mask": mask,
                "curve_idx": int(curve_idx), "flat_index": int(test_idx[curve_idx])}


def fig02_and_source(ROOT: Path, out_dir: Path, fig_dir: Path, config: dict):
    rep = pd.read_csv(out_dir / "per_curve_representative.csv")
    ref = rep[(rep["file_id"] == "F01") & (rep["direction"] == "Forward") & (rep["fold"] == 0) &
              (np.isclose(rep["fraction_target"], 0.1)) & (rep["sampling"] == "uniform") & (rep["method"] == "pca")].reset_index(drop=True)
    med = float(ref["rmse_nN"].median())
    curve_idx = int((ref["rmse_nN"] - med).abs().idxmin())
    panels = [(0.25, "uniform"), (0.10, "uniform"), (0.05, "uniform"),
              (0.25, "importance"), (0.10, "importance"), (0.05, "importance")]
    labels = ["a", "b", "c", "d", "e", "f"]
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.8), sharex=True)
    source_rows = []
    for ax, (frac, strategy), lab in zip(axes.ravel(), panels, labels):
        r = _reconstruct_rep_curve(ROOT, out_dir, config, frac, strategy, curve_idx)
        S = r["S"]; x = np.arange(S); t_us = r["time_us"]; z_nm = r["z_nm"]
        rm = {k: float(np.sqrt(np.mean((v - r["orig"]) ** 2))) for k, v in r["preds"].items()}
        ax.plot(x, r["orig"], color="black", lw=2.0, label="Original", zorder=5)
        ax.scatter(r["mask"], r["orig"][r["mask"]], s=18, facecolor="black", edgecolor="white", linewidth=0.5, zorder=6,
                   label="Retained samples")
        for method in METHOD_ORDER:
            lstyle = "-" if method == "pca" else ((0, (1.4, 1.4)) if method == "linear" else ((0, (4, 2)) if method == "pchip" else (0, (1, 1.6))))
            ax.plot(x, r["preds"][method], color=METHOD_COLOR[method], lw=1.25, ls=lstyle,
                    label=METHOD_LABEL[method], zorder=7 if method == "pca" else 4, alpha=0.95)
        ax.axvline(r["turn"], color="#666666", lw=0.9, ls=":", zorder=1)
        ax.axhline(0, color="#999999", lw=0.6, zorder=0)
        pct = 100.0 * len(r["mask"]) / S
        ax.set_title(f"({lab}) Hold-out curve: {pct:.1f}% retained, {strategy} mask", fontsize=10.0, pad=6)
        ax.set_xlim(0, S - 1)
        ax.set_ylabel("Force (nN)"); ax.set_xlabel("Sample index within wave period")
        ax.text(0.02, 0.97, f"RMSE (nN): PCA {rm['pca']:.3f} | PCHIP {rm['pchip']:.3f}\nCubic {rm['cubic']:.3f} | Linear {rm['linear']:.3f}",
                transform=ax.transAxes, fontsize=7.6, fontweight="bold", fontfamily=FONT, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BBBBBB", alpha=0.92, lw=0.6), zorder=10)
        _frame(ax)
        source_rows.append(pd.DataFrame({
            "panel": lab, "fraction_target": frac, "sampling": strategy, "method": "original",
            "sample_index": x, "time_us": t_us, "z_nm": z_nm, "force_nN": r["orig"],
            "is_retained_sample": np.isin(x, r["mask"]).astype(int)}))
        for method in METHOD_ORDER:
            source_rows.append(pd.DataFrame({
                "panel": lab, "fraction_target": frac, "sampling": strategy, "method": method,
                "sample_index": x, "time_us": t_us, "z_nm": z_nm, "force_nN": r["preds"][method],
                "is_retained_sample": np.isin(x, r["mask"]).astype(int)}))
    handles_labels = [Line2D([0], [0], color="black", lw=2.0, label="Original"),
                      Line2D([0], [0], color="none", marker="o", markerfacecolor="black", markeredgecolor="white", markersize=6, label="Retained samples")]
    for method in METHOD_ORDER:
        ls = "-" if method == "pca" else ((0, (1.4, 1.4)) if method == "linear" else ((0, (4, 2)) if method == "pchip" else (0, (1, 1.6))))
        handles_labels.append(Line2D([0], [0], color=METHOD_COLOR[method], lw=1.5, ls=ls, label=METHOD_LABEL[method]))
    fig.legend(handles=handles_labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=6,
               prop={"family": FONT, "weight": "bold", "size": 9.0}, frameon=False)
    fig.text(0.5, -0.02, "Representative held-out curve (file F01, Forward scan, fold 0, test curve index %d; closest-approach sample %d; sample interval %.3f µs)." % (curve_idx, r["turn"], float(t_us[1] - t_us[0])),
             ha="center", fontsize=8.0, fontweight="bold", fontfamily=FONT)
    fig.tight_layout(rect=(0, 0.01, 1, 0.985), h_pad=2.2, w_pad=1.5)
    paths = save_figure(fig, "Fig02_force_curves", fig_dir)
    src = fig_dir / "source_data"; src.mkdir(parents=True, exist_ok=True)
    pd.concat(source_rows, ignore_index=True).to_csv(src / "Fig02_force_curves.csv", index=False)
    return {"paths": paths, "curve_idx": curve_idx, "r": r}


# ---------------------------------------------------------------------------------------
# Figure 3 — reconstruction error vs retained fraction
# ---------------------------------------------------------------------------------------
def fig03_error_vs_fraction(out_dir: Path, fig_dir: Path):
    sm = pd.read_csv(out_dir / "summary_method.csv")
    src_dir = fig_dir / "source_data"; src_dir.mkdir(parents=True, exist_ok=True)
    cols = ["fraction_target", "sampling", "method", "n_test_curves", "retained_fraction_actual", "k_retained",
            "rmse_mean", "rmse_pooled_sd", "stratum_sem_rmse", "mae_mean", "nrmse_pct_mean", "r2_mean"]
    sm[cols].to_csv(src_dir / "Fig03_error_vs_fraction.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), sharey=True)
    for ax, strategy, lab in zip(axes, ["uniform", "importance"], ["a", "b"]):
        sub = sm[sm["sampling"] == strategy]
        for method in METHOD_ORDER:
            s = sub[sub["method"] == method].sort_values("fraction_target")
            x = s["fraction_target"].to_numpy() * 100
            y = s["rmse_mean"].to_numpy()
            ye = s["stratum_sem_rmse"].to_numpy()
            ax.errorbar(x, y, yerr=ye, color=METHOD_COLOR[method], marker=METHOD_MARKER[method], markersize=5.8,
                        lw=1.6, ls=MASK_LS[strategy] if strategy == "importance" else "-", capsize=2.5,
                        elinewidth=1.0, label=METHOD_LABEL[method], zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([5, 10, 25, 50]); ax.set_xticklabels(["5", "10", "25", "50"])
        ax.minorticks_off()
        ax.set_xlabel("Retained samples per curve (% of full wave period)")
        ax.set_title(f"{MASK_LABEL[strategy]} sampling", fontsize=10.5, pad=6)
        ax.grid(axis="y", which="major", color="#DDDDDD", lw=0.5, zorder=0)
        if strategy == "uniform":
            ax.text(0.03, 0.96, "100% retained = exact\nreconstruction (RMSE = 0)", transform=ax.transAxes, ha="left", va="top",
                    fontsize=7.6, fontweight="bold", fontfamily=FONT, color="#333333")
        else:
            ax.text(0.97, 0.035, "100% retained = exact\nreconstruction (RMSE = 0)", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7.6, fontweight="bold", fontfamily=FONT, color="#333333")
        _frame(ax)
        _panel(ax, lab, x=-0.11, y=1.04)
    axes[0].set_ylabel("Curve reconstruction RMSE (nN), pooled mean ± stratum SEM")
    handles = [Line2D([0], [0], color=METHOD_COLOR[m], marker=METHOD_MARKER[m], lw=1.6, label=METHOD_LABEL[m]) for m in METHOD_ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.065), ncol=4,
               prop={"family": FONT, "weight": "bold", "size": 9.0}, frameon=False)
    fig.tight_layout(rect=(0.01, 0.01, 1, 0.97), w_pad=2.0)
    paths = save_figure(fig, "Fig03_error_vs_fraction", fig_dir)
    return {"paths": paths}


# ---------------------------------------------------------------------------------------
# Figure 4 — data reduction vs physical measurement accuracy
# ---------------------------------------------------------------------------------------
def fig04_measurement_accuracy(out_dir: Path, fig_dir: Path):
    sm = pd.read_csv(out_dir / "summary_method.csv")
    rep = pd.read_csv(out_dir / "per_curve_representative.csv")
    src_dir = fig_dir / "source_data"; src_dir.mkdir(parents=True, exist_ok=True)
    cols = ["fraction_target", "sampling", "method", "n_test_curves", "retained_fraction_actual", "k_retained",
            "peak_mae_mean", "peak_mae_pct_mean", "peak_rmse_nN", "adh_mae_mean", "adh_mae_pct_mean", "adh_rmse_nN",
            "peak_bias_nN", "adh_bias_nN", "peak_corr_fisher", "adh_corr_fisher"]
    sm[cols].to_csv(src_dir / "Fig04_measurement_vs_fraction.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 9.6))
    line_panels = [((0, 0), "uniform", "peak", "a"), ((0, 1), "uniform", "adh", "b"),
                   ((1, 0), "importance", "peak", "d"), ((1, 1), "importance", "adh", "e")]
    for (r, c), strategy, kind, lab in line_panels:
        ax = axes[r, c]
        sub = sm[sm["sampling"] == strategy]
        for method in METHOD_ORDER:
            s = sub[sub["method"] == method].sort_values("fraction_target")
            x = s["fraction_target"].to_numpy() * 100
            ycol = "peak_mae_mean" if kind == "peak" else "adh_mae_mean"
            ecol = "stratum_sem_peak_mae" if kind == "peak" else "stratum_sem_adh_mae"
            # stratum SEM may not exist; compute from pooled sd / sqrt effective n if needed
            if ecol in s.columns:
                ye = s[ecol].to_numpy()
            else:
                ye = s["peak_mae_pooled_sd"].to_numpy() / np.sqrt(s["n_test_curves"].to_numpy()) if kind == "peak" else s["adh_mae_pooled_sd"].to_numpy() / np.sqrt(s["n_test_curves"].to_numpy())
            ax.errorbar(x, s[ycol].to_numpy(), yerr=ye, color=METHOD_COLOR[method], marker=METHOD_MARKER[method],
                        markersize=5.5, lw=1.5, capsize=2.5, elinewidth=1.0, label=METHOD_LABEL[method])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([5, 10, 25, 50]); ax.set_xticklabels(["5", "10", "25", "50"])
        ax.minorticks_off()
        ax.set_xlabel("Retained samples per curve (%) — data-size reduction = 1 − retained fraction")
        ylab = "Peak repulsive force MAE (nN)" if kind == "peak" else "Adhesion magnitude MAE (nN)"
        ax.set_ylabel(ylab)
        title = "Peak force" if kind == "peak" else "Adhesion magnitude"
        ax.set_title(f"{title}: {MASK_LABEL[strategy]}", fontsize=10.0, pad=6)
        ax.grid(axis="y", which="major", color="#DDDDDD", lw=0.5, zorder=0)
        _frame(ax); _panel(ax, lab, x=-0.15, y=1.04)
    # Scatter parity panels (c) and (f): representative file F01 Forward, PCA + importance, 10%
    sub = rep[(rep["file_id"] == "F01") & (rep["direction"] == "Forward") & (np.isclose(rep["fraction_target"], 0.1)) &
              (rep["sampling"] == "importance") & (rep["method"] == "pca")].copy()
    parity_specs = [((0, 2), "c", "orig_peak_nN", "pred_peak_nN", "Peak repulsive force (nN)", "Peak force parity"),
                    ((1, 2), "f", "orig_adh_nN", "pred_adh_nN", "Adhesion magnitude (nN)", "Adhesion parity")]
    for (r, c), lab, ocol, pcol, axis_lab, title in parity_specs:
        ax = axes[r, c]
        xo = sub[ocol].to_numpy(); yp = sub[pcol].to_numpy()
        folds = sub["fold"].to_numpy()
        fold_colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
        for f in sorted(np.unique(folds)):
            m = folds == f
            ax.scatter(xo[m], yp[m], s=9, alpha=0.55, color=fold_colors[int(f) % 4], edgecolor="none", label=f"Fold {int(f)}")
        lo = float(min(xo.min(), yp.min())); hi = float(max(xo.max(), yp.max()))
        pad = 0.03 * (hi - lo if hi > lo else 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", lw=1.2, ls="--", label="1:1")
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Original " + axis_lab.lower()); ax.set_ylabel("Reconstructed " + axis_lab.lower())
        mae = float(np.mean(np.abs(yp - xo))); corr = float(np.corrcoef(xo, yp)[0, 1])
        ax.set_title(f"{title}: PCA + importance, 10%", fontsize=10.0, pad=6)
        ax.text(0.03, 0.97, f"MAE = {mae:.3f} nN\nr = {corr:.4f}\nn = {len(xo)}", transform=ax.transAxes, va="top", ha="left",
                fontsize=8.0, fontweight="bold", fontfamily=FONT, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#BBBBBB", alpha=0.9, lw=0.6))
        _frame(ax); _panel(ax, lab, x=-0.15, y=1.04)
        _legend(ax, loc="lower right", fontsize=7.2, handletextpad=0.3, borderaxespad=0.3)
        out = sub[["fold", "rmse_nN", "peak_abs_err_nN", "adh_abs_err_nN", "orig_peak_nN", "pred_peak_nN", "orig_adh_nN", "pred_adh_nN"]].copy()
        out.insert(0, "file_id", "F01"); out.insert(1, "direction", "Forward"); out.insert(2, "fraction_target", 0.1)
        out.insert(3, "sampling", "importance"); out.insert(4, "method", "pca")
        out.to_csv(src_dir / f"Fig04_parity_{'peak' if r == 0 else 'adhesion'}.csv", index=False)
    handles = [Line2D([0], [0], color=METHOD_COLOR[m], marker=METHOD_MARKER[m], lw=1.5, label=METHOD_LABEL[m]) for m in METHOD_ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4,
               prop={"family": FONT, "weight": "bold", "size": 9.0}, frameon=False)
    fig.tight_layout(rect=(0.01, 0.01, 1, 0.975), h_pad=2.2, w_pad=2.0)
    paths = save_figure(fig, "Fig04_measurement_accuracy", fig_dir)
    return {"paths": paths}


# ---------------------------------------------------------------------------------------
# Figure 5 — baseline and sampling-mask comparison bars
# ---------------------------------------------------------------------------------------
def fig05_baseline_comparison(out_dir: Path, fig_dir: Path):
    sm = pd.read_csv(out_dir / "summary_method.csv")
    src_dir = fig_dir / "source_data"; src_dir.mkdir(parents=True, exist_ok=True)
    metrics = [("rmse_mean", "Curve RMSE (nN)", 0.1, "a"), ("rmse_mean", "Curve RMSE (nN)", 0.05, "b"),
               ("peak_mae_mean", "Peak repulsive force MAE (nN)", 0.1, "c"),
               ("adh_mae_mean", "Adhesion magnitude MAE (nN)", 0.1, "d")]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))
    rows = []
    x = np.arange(len(METHOD_ORDER)); width = 0.36
    for ax, (metric, ylab, frac, lab) in zip(axes.ravel(), metrics):
        sub = sm[np.isclose(sm["fraction_target"], frac)]
        v_uni = []; v_imp = []; e_uni = []; e_imp = []
        for method in METHOD_ORDER:
            su = sub[(sub["method"] == method) & (sub["sampling"] == "uniform")]
            si = sub[(sub["method"] == method) & (sub["sampling"] == "importance")]
            v_uni.append(float(su[metric].iloc[0]) if len(su) else np.nan)
            v_imp.append(float(si[metric].iloc[0]) if len(si) else np.nan)
            e_uni.append(float(su[metric].iloc[0]) * 0 + 0.0 if len(su) else 0.0)
            e_imp.append(float(si[metric].iloc[0]) * 0 + 0.0 if len(si) else 0.0)
            rows.append({"panel": lab, "metric": metric, "fraction_target": frac, "method": method,
                         "sampling": "uniform", "value": v_uni[-1], "unit": "nN"})
            rows.append({"panel": lab, "metric": metric, "fraction_target": frac, "method": method,
                         "sampling": "importance", "value": v_imp[-1], "unit": "nN"})
        for i, method in enumerate(METHOD_ORDER):
            b1 = ax.bar(i - width / 2, v_uni[i], width, color=METHOD_COLOR[method], edgecolor="black", linewidth=0.8, zorder=2)
            b2 = ax.bar(i + width / 2, v_imp[i], width, color="white", edgecolor=METHOD_COLOR[method], linewidth=1.3, hatch="////", zorder=2)
            for bar, val in [(b1[0], v_uni[i]), (b2[0], v_imp[i])]:
                if np.isfinite(val) and val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, val * 1.10, f"{val:.2f}" if val >= 0.1 else f"{val:.3f}",
                            ha="center", va="bottom", fontsize=7.4, fontweight="bold", fontfamily=FONT, rotation=90)
        ax.set_yscale("log")
        finite = [v for v in v_uni + v_imp if np.isfinite(v) and v > 0]
        ax.set_ylim(min(finite) * 0.45, max(finite) * 4.5)
        ax.set_xticks(x); ax.set_xticklabels([METHOD_LABEL[m] for m in METHOD_ORDER], rotation=12, ha="right")
        ax.set_ylabel(ylab)
        ax.set_title(f"{ylab.split(' (')[0]}: {frac*100:.0f}% retained samples", fontsize=10.0, pad=6)
        ax.grid(axis="y", which="major", color="#DDDDDD", lw=0.5, zorder=0)
        _frame(ax); _panel(ax, lab, x=-0.12, y=1.045)
    handles = [Line2D([0], [0], marker="s", color="none", markerfacecolor=METHOD_COLOR[m], markeredgecolor="black", markersize=8, label=METHOD_LABEL[m]) for m in METHOD_ORDER]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="#0072B2", edgecolor="black", label="Uniform sampling"),
                plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#0072B2", hatch="////", label="Training-derived importance")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=6,
               prop={"family": FONT, "weight": "bold", "size": 8.6}, frameon=False)
    fig.tight_layout(rect=(0.01, 0.01, 1, 0.975), h_pad=2.2, w_pad=2.0)
    paths = save_figure(fig, "Fig05_baseline_comparison", fig_dir)
    pd.DataFrame(rows).to_csv(src_dir / "Fig05_baseline_bars.csv", index=False)
    return {"paths": paths}


# ---------------------------------------------------------------------------------------
# Figure 6 — representative failure cases
# ---------------------------------------------------------------------------------------
def fig06_failure_cases(out_dir: Path, fig_dir: Path, config: dict):
    fails = pd.read_csv(out_dir / "failure_cases.csv")
    npz = np.load(out_dir / "failure_curves.npz")
    hyper = pd.read_csv(out_dir / "pca_hyperparameters.csv")
    src_dir = fig_dir / "source_data"; src_dir.mkdir(parents=True, exist_ok=True)

    def pick(bucket, method, sampling, frac):
        s = fails[(fails["bucket"] == bucket) & (fails["method"] == method) &
                  (fails["sampling"] == sampling) & (np.isclose(fails["fraction_target"], frac))]
        if len(s) == 0:
            return None
        return s.sort_values("metric_value", ascending=False).iloc[0]

    specs = [
        ("a", "worst_rmse", "pca", "uniform", 0.05, "PCA + uniform, 5%: worst RMSE case"),
        ("b", "worst_rmse", "pchip", "uniform", 0.05, "PCHIP + uniform, 5%: worst RMSE case"),
        ("c", "worst_adh_err", "pchip", "uniform", 0.05, "PCHIP + uniform, 5%: worst adhesion error"),
        ("d", "worst_peak_err", "cubic", "uniform", 0.05, "Cubic spline + uniform, 5%: worst peak-force error"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))
    source_rows = []
    infos = {f["file_id"]: f for f in json.load(open(out_dir / "eval_metadata.json", encoding="utf-8"))["files_evaluated"]}
    for ax, (lab, bucket, method, sampling, frac, title) in zip(axes.ravel(), specs):
        row = pick(bucket, method, sampling, frac)
        if row is None:
            ax.axis("off"); continue
        fid = row["file_id"]; direction = row["direction"]; fold = int(row["fold"])
        keystr = f"{bucket}|{fid}|{direction}|{method}|{sampling}|{frac:g}"
        orig = np.asarray(npz[keystr + "|orig"], dtype=float); pred = np.asarray(npz[keystr + "|pred"], dtype=float)
        S = len(orig); x = np.arange(S)
        info = infos[fid]
        turn = 84 if S == 166 else (151 if S == 300 else int(S // 2))
        h = hyper[(hyper["file_id"] == fid) & (hyper["direction"] == direction) & (hyper["fold"] == fold) &
                  (np.isclose(hyper["fraction_target"], frac)) & (hyper["sampling"] == sampling)]
        mask = np.array([int(v) for v in str(h["mask_indices"].iloc[0]).split(";")], dtype=int) if len(h) else np.array([], dtype=int)
        ax.plot(x, orig, color="black", lw=1.9, label="Original", zorder=4)
        ax.plot(x, pred, color=METHOD_COLOR[method], lw=1.6, ls="-" if sampling == "uniform" else "--", label="Reconstructed", zorder=5)
        if len(mask):
            ax.scatter(mask, orig[mask], s=16, facecolor=METHOD_COLOR[method], edgecolor="black", linewidth=0.45, zorder=6, label="Retained samples")
        ax.axvline(turn, color="#666666", lw=0.9, ls=":", zorder=1)
        ax.axhline(0, color="#999999", lw=0.6, zorder=0)
        ax.set_xlabel("Sample index within wave period"); ax.set_ylabel("Force (nN)")
        ax.set_title(f"({lab}) {title}", fontsize=9.6, pad=6)
        pixel = int(row["flat_pixel_index"])
        txt = (f"File {fid} ({direction}, fold {fold}) — flat pixel {pixel}\n"
               f"RMSE = {float(row['rmse_nN']):.3f} nN\n"
               f"|ΔPeak| = {float(row['peak_abs_err_nN']):.3f} nN; |ΔAdh| = {float(row['adh_abs_err_nN']):.3f} nN")
        ax.text(0.025, 0.975, txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.5, fontweight="bold",
                fontfamily=FONT, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#BBBBBB", alpha=0.93, lw=0.6), zorder=10)
        _legend(ax, loc="lower right", fontsize=7.4, handletextpad=0.4, borderaxespad=0.4)
        _frame(ax)
        source_rows.append(pd.DataFrame({
            "panel": lab, "bucket": bucket, "file_id": fid, "file_name": row["file_name"], "direction": direction,
            "fold": fold, "method": method, "sampling": sampling, "fraction_target": frac,
            "k_retained": int(len(mask)), "flat_pixel_index": pixel, "sample_index": x, "original_nN": orig,
            "reconstructed_nN": pred, "is_retained_sample": np.isin(x, mask).astype(int),
            "rmse_nN": float(row["rmse_nN"]), "peak_abs_err_nN": float(row["peak_abs_err_nN"]),
            "adh_abs_err_nN": float(row["adh_abs_err_nN"]), "metric_value": float(row["metric_value"]),
        }))
    fig.tight_layout(h_pad=2.4, w_pad=1.8)
    paths = save_figure(fig, "Fig06_failure_cases", fig_dir)
    if source_rows:
        pd.concat(source_rows, ignore_index=True).to_csv(src_dir / "Fig06_failure_cases.csv", index=False)
    return {"paths": paths}


def generate_all_figures(ROOT: Path, out_dir: Path, result: dict | None = None):
    ROOT = Path(ROOT); out_dir = Path(out_dir); fig_dir = ROOT / "figures"; fig_dir.mkdir(exist_ok=True)
    font_info = setup_style()
    (out_dir / "figure_font_check.json").write_text(json.dumps(font_info, indent=1), encoding="utf-8")
    config = json.loads((ROOT / "configs" / "experiment.json").read_text(encoding="utf-8"))
    out = {}
    out["Fig01"] = fig01_methodology(fig_dir)
    out["Fig02"] = fig02_and_source(ROOT, out_dir, fig_dir, config)
    out["Fig03"] = fig03_error_vs_fraction(out_dir, fig_dir)
    out["Fig04"] = fig04_measurement_accuracy(out_dir, fig_dir)
    out["Fig05"] = fig05_baseline_comparison(out_dir, fig_dir)
    out["Fig06"] = fig06_failure_cases(out_dir, fig_dir, config)
    (out_dir / "figures_generated.json").write_text(json.dumps({k: [str(p) for p in (v.get("paths", []) if isinstance(v, dict) else v)] for k, v in out.items()}, indent=1), encoding="utf-8")
    return out


def generate_all_figures_from_disk(ROOT: Path, out_dir: Path):
    return generate_all_figures(ROOT, out_dir, result=None)
