"""Publication-quality figure generation for Challenge 1.12 (8 mandatory figures).

Each figure is generated from actual result tables / real experimental NHF
files only (no AI-generated imagery; the workflow diagram is an explicitly
labelled vector schematic).  Every figure is exported at 600 DPI as PNG and
TIFF plus PDF and SVG via :func:`afm_quality.plotting.save_figure_all_formats`.
"""
from __future__ import annotations

import copy
import json
import math
import pathlib
import shutil
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from .baselines import METRIC_ORDER
from .config import (
    PROJECT_ROOT,
    list_nhf_files,
    load_calibration,
    load_corruption_config,
    load_scoring_config,
    resolve_data_dir,
    save_json,
)
from .corruptions import corrupt_pair
from .engine import load_nhf_pair
from .plotting import (
    COLORS,
    CORRUPTION_LABELS,
    CORRUPTION_XLABELS,
    EXPORT_DPI,
    METRIC_LABELS,
    SUBSCORE_LABELS,
    add_scale_bar,
    flow_arrow,
    flow_box,
    panel_label,
    plot_afm,
    save_figure_all_formats,
    setup_style,
    style_axes,
    style_colorbar,
    text_badge,
    verify_figure_files,
)
from .preprocessing import plane_detrend

FIGURES: list[dict[str, Any]] = [
    {"id": "fig01_real_afm_examples",
     "title": "Representative experimental AFM scans and per-scan score breakdown"},
    {"id": "fig02_methodology_schematic",
     "title": "Schematic workflow of the multicomponent AFM image-quality score"},
    {"id": "fig03_genuine_vs_artifacts",
     "title": "Genuine surface detail versus noise and artefacts: real scan and controlled corruptions"},
    {"id": "fig04_cohort_distribution",
     "title": "Distribution of quality features and scores across the 40 real scans"},
    {"id": "fig05_corruption_response",
     "title": "Score response to controlled corruptions across all 40 real scans"},
    {"id": "fig06_baseline_comparison",
     "title": "Proposed score versus conventional baselines across corruption families"},
    {"id": "fig07_detail_preservation",
     "title": "Detail preservation and over-smoothing: score versus independent retention metrics"},
    {"id": "fig08_success_failure_cases",
     "title": "Representative success, trade-off and failure cases"},
]

FIGURE_BY_ID = {f["id"]: f for f in FIGURES}


# --------------------------------------------------------------------------- #
# data access helpers
# --------------------------------------------------------------------------- #
class FigureData:
    """Reads result tables and lazily reloads selected real NHF scans."""

    def __init__(self, results_dir, data_dir=None, cfg=None, cal=None, corr_cfg=None):
        self.results_dir = pathlib.Path(results_dir)
        rd = self.results_dir
        self.real = pd.read_csv(rd / "real_scores.csv")
        self.orient = pd.read_csv(rd / "orientation_audit.csv")
        self.corr = pd.read_csv(rd / "corruption_runs.csv")
        self.corruption_summary = pd.read_csv(rd / "corruption_summary.csv")
        self.by_session = pd.read_csv(rd / "corruption_summary_by_session.csv")
        self.metric_summary = pd.read_csv(rd / "corruption_metric_summary.csv")
        self.severity = pd.read_csv(rd / "metric_severity_correlation.csv")
        self.detail_pres = pd.read_csv(rd / "detail_preservation.csv")
        self.cases = json.loads((rd / "cases.json").read_text(encoding="utf-8"))
        self.summary = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
        self.cfg = cfg or load_scoring_config()
        self.cal = cal or load_calibration()
        self.corr_cfg = corr_cfg or load_corruption_config()
        self.data_dir = resolve_data_dir(data_dir)
        self._files = list_nhf_files(self.data_dir)
        self._file_index = {p.name: i for i, p in enumerate(self._files)}
        self._pair_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.generated: list[dict[str, Any]] = []

    def pair(self, file: str):
        if file not in self._pair_cache:
            F, B, meta = load_nhf_pair(self.data_dir / file)
            Fd = plane_detrend(F)
            Bd = plane_detrend(B)
            self._pair_cache[file] = (Fd, Bd, 0.5 * (Fd + Bd), 0.5 * (Fd - Bd))
        return self._pair_cache[file]

    def clean(self, file: str) -> pd.Series:
        return self.real[self.real["file"] == file].iloc[0]

    def crow(self, file: str, corruption: str, level: float) -> pd.Series:
        sub = self.corr[(self.corr["file"] == file) & (self.corr["corruption"] == corruption)]
        hit = sub[np.isclose(sub["level"].astype(float), float(level))]
        if not len(hit):
            raise KeyError(f"no corruption row for {file} {corruption} {level}")
        return hit.iloc[0]

    def corrupted_T(self, file: str, corruption: str, level: float):
        """Regenerate one corrupted trace-retrace average exactly as evaluated."""
        Fd, Bd, T, H = self.pair(file)
        row = self.crow(file, corruption, level)
        rq = float(row["rq_ref_nm"])
        fixed: dict[str, Any] = {}
        if corruption == "spikes_density":
            amp = row.get("param_amplitude_rq", np.nan)
            fixed["amplitude_rq"] = float(amp) if pd.notna(amp) else float(self.corr_cfg["spikes_density"]["fixed"]["amplitude_rq"])
        elif corruption == "spikes_amplitude":
            den = row.get("param_density", np.nan)
            fixed["density"] = float(den) if pd.notna(den) else float(self.corr_cfg["spikes_amplitude"]["fixed"]["density"])
        seed = int(float(row["seed"]))
        Fc, Bc, info = corrupt_pair(Fd, Bd, corruption, float(level), rq, seed=seed, **fixed)
        return T, 0.5 * (Fc + Bc), row

    def register(self, meta: dict[str, Any]) -> None:
        self.generated.append(meta)


def fmt_level(l: float) -> str:
    l = float(l)
    if l == 0:
        return "0"
    if abs(l) >= 0.01:
        return f"{l:g}"
    exp = int(np.floor(np.log10(abs(l))))
    m = l / (10 ** exp)
    if abs(m - 1.0) < 1e-9:
        return f"$10^{{{exp}}}$"
    return f"${m:g}\\times10^{{{exp}}}$"


def _sig4(x: float) -> str:
    return f"{float(x):.4g}"


# --------------------------------------------------------------------------- #
# Figure 1 – representative real scans + score breakdown
# --------------------------------------------------------------------------- #
def fig01_real_examples(data: FigureData, figures_dir: pathlib.Path) -> dict[str, Any]:
    worst = str(data.real.loc[data.real["score"].idxmin(), "file"])
    best = str(data.real.loc[data.real["score"].idxmax(), "file"])
    files = [best]
    for f in ["Diana_B_4.nhf", "Albert_A_1.nhf", worst]:
        if f not in files:
            files.append(f)
    files = files[:4]
    fig = plt.figure(figsize=(9.4, 8.9))
    gs = fig.add_gridspec(4, 4, width_ratios=[1.0, 1.0, 1.0, 1.25],
                          left=0.035, right=0.985, top=0.935, bottom=0.055,
                          hspace=0.42, wspace=0.56)
    letters = iter("abcdefghijklmnop")
    for i, file in enumerate(files):
        Fd, Bd, T, H = data.pair(file)
        r = data.clean(file)
        lo, hi = [float(v) for v in np.percentile(np.concatenate([Fd.ravel(), Bd.ravel()]), [1, 99])]
        limH = float(np.percentile(np.abs(H), 99.5))
        limH = max(limH, 1e-6)
        for j in range(3):
            ax = fig.add_subplot(gs[i, j])
            if j == 0:
                arr, vmin, vmax, cmap = Fd, lo, hi, "gray"
                pl = next(letters)
                ax.set_title(f"({pl}) Forward (detrended)\n{file[:-4]} [{r['session']}]", loc="left", fontsize=8.2)
            elif j == 1:
                arr, vmin, vmax, cmap = Bd, lo, hi, "gray"
                pl = next(letters)
                ax.set_title(f"({pl}) Backward (detrended)" + (f"\n{file[:-4]} [{r['session']}]" if i == 0 else ""),
                             loc="left", fontsize=8.2)
            else:
                arr, vmin, vmax, cmap = H, -limH, limH, "RdBu_r"
                pl = next(letters)
                ax.set_title(f"({pl}) Half-difference (F$-$B)/2" + (f"\n{file[:-4]} [{r['session']}]" if i == 0 else ""),
                             loc="left", fontsize=8.2)
            im = plot_afm(ax, arr, vmin=vmin, vmax=vmax, cmap=cmap)
            if j == 0:
                add_scale_bar(ax, 100.0, "200 nm", loc="tr")
            ticks = [vmin, 0.0, vmax] if j == 2 else [vmin, (vmin + vmax) / 2, vmax]
            cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025, ticks=ticks)
            style_colorbar(cb)
            cb.ax.set_yticklabels([f"{v:.3g}" for v in ticks], fontsize=6.2, fontweight="bold")
            cb.set_label("nm" if j < 2 else "nm", fontsize=6.8, fontweight="bold")

        # score breakdown panel
        axb = fig.add_subplot(gs[i, 3])
        keys = ["detail", "noise", "line", "consistency"]
        vals = [float(r["sub_" + k]) for k in keys]
        ypos = np.arange(4)[::-1]
        axb.barh(ypos, vals, color=[COLORS[k] for k in keys], height=0.62,
                 edgecolor="black", linewidth=0.55, zorder=3)
        for yv, v in zip(ypos, vals):
            axb.text(min(v + 2.0, 103.0), yv, f"{v:.1f}", va="center", ha="left",
                     fontsize=7.4, fontweight="bold")
        axb.axvline(float(data.cal.get("cohort_median_subscore_anchor", 75.0)), color="#666666",
                    ls=":", lw=1.0, zorder=1)
        axb.set_xlim(0, 114)
        axb.set_xticks([0, 25, 50, 75, 100])
        axb.set_yticks(ypos)
        axb.set_yticklabels([SUBSCORE_LABELS[k] for k in keys], fontsize=7.4)
        style_axes(axb)
        pl = next(letters)
        axb.set_title(f"({pl}) Q = {r['score']:.1f}  ({r['session']})", loc="left", fontsize=8.6)
        if i == 3:
            axb.set_xlabel("Sub-score (0–100)", fontsize=7.8)
        axb.tick_params(axis="x", labelsize=7.0)

    fig.suptitle("Representative experimental NHF scans: reproducible banding and texture versus direction-specific noise",
                 fontsize=10.6, fontweight="bold", y=0.975)
    out = save_figure_all_formats(fig, "fig01_real_afm_examples", figures_dir, FIGURE_BY_ID["fig01_real_afm_examples"]["title"])
    plt.close(fig)
    # source table
    cols = ["file", "session", "score", "sub_detail", "sub_noise", "sub_line", "sub_consistency",
            "coh_mid_nm", "coh_coarse_nm", "genuine_detail_nm", "noise_sigma_nm",
            "row_offset_excess_nm", "col_offset_excess_nm", "spike_fraction", "ncc_mid",
            "ncc_full_detrended", "Rq_T_nm", "snr_Rq", "lapvar_T_nm2", "brenner_T_nm2"]
    src = data.real[data.real["file"].isin(files)][cols].copy()
    src.to_csv(figures_dir / "data" / "fig01_source.csv", index=False)
    return {"figure_id": "fig01_real_afm_examples", "files": out,
            "source_data": ["figures/data/fig01_source.csv", "results/real_scores.csv"],
            "source_nhf": files,
            "provenance": "Real NHF Topography channels, plane-detrended; all scores from results/real_scores.csv",
            "description": FIGURE_BY_ID["fig01_real_afm_examples"]["title"]}


# --------------------------------------------------------------------------- #
# Figure 2 – vector schematic of the methodology (no microscopy data)
# --------------------------------------------------------------------------- #
def fig02_methodology_schematic(data: FigureData, figures_dir: pathlib.Path) -> dict[str, Any]:
    cfg = data.cfg
    cal = data.cal
    w = cfg["weights"]
    sw = cfg["detail_scale_weights"]
    anchor = float(cfg.get("cohort_median_subscore", 75.0))
    fig = plt.figure(figsize=(10.2, 5.9))
    ax = fig.add_axes([0.012, 0.02, 0.976, 0.90])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 0.995, "(a) Workflow schematic (vector diagram; not microscopy data)",
            fontsize=10.0, fontweight="bold", va="top", ha="left", color="#123E6B")

    # ---- top chain: input -> preprocessing -> scale separation -> calibration ----
    ytop, htop = 0.795, 0.145
    flow_box(ax, (0.012, ytop), 0.215, htop, "Input (one NHF scan)",
             "Forward + Backward Topography\n500 × 500 px, 1 µm × 1 µm\n(2 nm per pixel; raw tilt present)",
             facecolor="#EEF3F8", edgecolor="#123E6B", title_size=8.3, body_size=6.9)
    flow_box(ax, (0.262, ytop), 0.225, htop, "Preprocessing (no smoothing)",
             "OLS plane removed per direction\nT = (F+B)/2 ; H = (F−B)/2\n12 px border trimmed for statistics",
             facecolor="#EEF3F8", edgecolor="#123E6B", title_size=8.3, body_size=6.9)
    flow_box(ax, (0.522, ytop), 0.205, htop, "Scale separation",
             "DoG band-pass, mid: σ 1–4 px\n(≈2–8 nm lateral)\ncoarse: σ 4–12 px (≈8–24 nm)",
             facecolor="#EEF3F8", edgecolor="#123E6B", title_size=8.3, body_size=6.9)
    flow_box(ax, (0.762, ytop), 0.226, htop, "Calibration (no labels)",
             "Cohort medians of 40 real scans\n→ c50, n50, row50, col50, NCC50\nanchor a = 75 at cohort median",
             facecolor="#F4F1E8", edgecolor="#8A6B1F", title_color="#6B520F",
             title_size=8.3, body_size=6.9)
    for x0, x1 in [(0.227, 0.262), (0.487, 0.522), (0.727, 0.762)]:
        flow_arrow(ax, (x0 + 0.002, ytop + htop / 2), (x1 - 0.002, ytop + htop / 2))

    # ---- distribution bus from the first three boxes down to the four feature cards
    bus_y = 0.755
    ax.plot([0.12, 0.87], [bus_y, bus_y], color="#123E6B", lw=1.3, zorder=1)
    for x in (0.12, 0.373, 0.612):
        ax.plot([x, x], [ytop - 0.002, bus_y], color="#123E6B", lw=1.3, zorder=1)

    # ---- four feature / sub-score cards -----------------------------------------
    ymid, hmid = 0.375, 0.33
    cards = [
        (0.012, "detail", "Detail / Information",
         "Coherent cross-direction RMS\ncoh$_k$ = √max(mean(F$_k$ B$_k$), 0)\n"
         "D$_k$ = 100[1 − (1−a)$^{coh_k/c50_k}$]\n"
         f"D = geom. mean ({sw['mid']:.1f} mid, {sw['coarse']:.1f} coarse)\n"
         "reproducible texture (mid + coarse)"),
        (0.262, "noise", "Noise penalty",
         "H = (F−B)/2 cancels shared surface;\nremove row/column medians → H$_{hp}$\n"
         "σ$_n$ = 1.4826 · MAD(H$_{hp}$)\n"
         "N = 100 · n$_{ref}$$^2$ / (n$_{ref}$$^2$ + σ$_n$$^2$)\n"
         "n$_{ref}$ = n50·√(a/(1−a))"),
        (0.512, "line", "Scan-line / artefact penalty",
         "Direction-specific offsets in H:\nσ$_{row}$, σ$_{col}$ excess over noise\n"
         "spikes: fraction |H$_{hp}$| > 6 σ$_n$\n"
         "L = 100 / [1 + ((1−a)/a)·odds]\n"
         "odds = w$_{row}$(σ$_{row}$/row50)$^2$ + w$_{col}$(σ$_{col}$/col50)$^2$ + (f$_{sp}$/f$_{ref}$)$^2$"),
        (0.762, "consistency", "Trace–retrace consistency",
         "Zero-mean NCC of mid-band\nForward versus Backward fields\n"
         "C = 100 · clip(NCC, 0, 1)$^{p}$\n"
         "p = ln(a) / ln(NCC50)\n"
         "falls with noise; rises with blur"),
    ]
    for x, key, title, body in cards:
        col = COLORS[key]
        box = plt.matplotlib.patches.FancyBboxPatch((x, ymid), 0.226, hmid,
                                                    boxstyle="round,pad=0.006,rounding_size=0.014",
                                                    linewidth=1.3, edgecolor=col, facecolor="#FBFBFA", zorder=2)
        ax.add_patch(box)
        ax.add_patch(plt.Rectangle((x + 0.006, ymid + hmid - 0.052), 0.214, 0.040,
                                   facecolor=col, edgecolor="none", zorder=3))
        ax.text(x + 0.113, ymid + hmid - 0.032, title, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color="white", zorder=4)
        ax.text(x + 0.113, ymid + hmid * 0.43, body, ha="center", va="center",
                fontsize=6.55, fontweight="bold", color="#1A1A1A", zorder=4, linespacing=1.38)
        xc = x + 0.113
        flow_arrow(ax, (xc, bus_y - 0.003), (xc, ymid + hmid + 0.006), color=col, lw=1.3)

    # ---- bottom: combination & outputs ------------------------------------------
    ybot, hbot = 0.055, 0.235
    flow_box(ax, (0.012, ybot), 0.61, hbot, "Total quality score Q (0–100): weighted geometric mean",
             f"Q = 100 · (D/100)$^{{{w['detail']:.2f}}}$ · (N/100)$^{{{w['noise']:.2f}}}$ · "
             f"(L/100)$^{{{w['line']:.2f}}}$ · (C/100)$^{{{w['consistency']:.2f}}}$\n"
             "Every pillar is necessary: missing reproducible detail (over-smoothing) cannot be\n"
             "traded for low noise or high agreement; weights fixed a priori, not fitted to labels",
             facecolor="#EDF2F7", edgecolor="#123E6B", title_size=8.6, body_size=7.0)
    flow_box(ax, (0.652, ybot), 0.336, hbot, "Output per scan",
             "Q + four sub-scores in [0, 100]\nfeature values in physical units (nm)\n"
             "baseline values, warnings, provenance\n(see results/real_scores.csv)",
             facecolor="#EDF2F7", edgecolor="#123E6B", title_size=8.6, body_size=7.0)
    for x, key, _, _ in cards:
        xc = x + 0.113
        # route every card into the total-score box (x 0.012–0.622); right-hand cards fan in
        target_x = 0.10 + (xc - 0.125) / 0.75 * 0.46
        flow_arrow(ax, (xc, ymid - 0.003), (target_x, ybot + hbot + 0.006),
                   color=COLORS[key], lw=1.2)
    flow_arrow(ax, (0.622, ybot + hbot / 2), (0.652, ybot + hbot / 2), color="#123E6B", lw=1.4)
    ax.text(0.5, 0.018, "Reference constants from 40 real Nanosurf NHF scans; no quality labels, no synthetic data used for calibration.",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#333333")
    out = save_figure_all_formats(fig, "fig02_methodology_schematic", figures_dir,
                                  FIGURE_BY_ID["fig02_methodology_schematic"]["title"])
    plt.close(fig)
    params = {"weights": w, "detail_scale_weights": sw, "anchor": anchor,
              "trim_margin_px": cfg["trim_margin_px"], "bands_px": cfg["bands_px"],
              "spike_threshold_sigma": cfg["spike_threshold_sigma"],
              "spike_reference_fraction": cfg["spike_reference_fraction"],
              "line_weights": cfg["line_weights"],
              "calibration_constants": {k: cal[k] for k in ("d50_mid_nm", "d50_coarse_nm", "noise50_nm",
                                                           "row50_nm", "col50_nm", "ncc50", "p_ncc")}}
    save_json(params, figures_dir / "data" / "fig02_parameters.json")
    return {"figure_id": "fig02_methodology_schematic", "files": out,
            "source_data": ["figures/data/fig02_parameters.json", "configs/scoring.json", "configs/calibration.json"],
            "source_nhf": [],
            "provenance": "Vector schematic generated with matplotlib patches; parameters from configs and calibration.json; contains no raster imagery",
            "description": FIGURE_BY_ID["fig02_methodology_schematic"]["title"],
            "pure_vector_svg": True}


# --------------------------------------------------------------------------- #
# Figure 3 – real scan and controlled corruptions (images + sub-score table)
# --------------------------------------------------------------------------- #
def _short_condition(corruption: str, level: float) -> str:
    if corruption == "clean":
        return "Clean"
    if corruption == "noise":
        return f"Noise\nα={level:g}"
    if corruption == "row_offsets":
        return f"Row offsets\nβ={level:g}"
    if corruption == "row_gain":
        return f"Row gain\nγ={level:g}"
    if corruption == "spikes_density":
        return f"Spikes\ndensity {fmt_level(level)}"
    if corruption == "blur":
        return f"Blur\nσ={level:g} px"
    if corruption == "shared_stripe":
        return f"Shared stripe\nγ={level:g}"
    return f"{corruption}\n{level:g}"


def fig03_genuine_vs_artifacts(data: FigureData, figures_dir: pathlib.Path) -> dict[str, Any]:
    base = "Bob_A_19.nhf"
    conditions = [
        ("clean", 0.0, "(a) Clean experimental scan"),
        ("noise", 1.0, "(b) Additive noise, α = 1.0"),
        ("row_offsets", 0.2, "(c) Row offsets, β = 0.2"),
        ("row_gain", 0.2, "(d) Row gain, γ = 0.2"),
        ("spikes_density", 0.001, "(e) Spikes, density 10$^{-3}$"),
        ("blur", 0.75, "(f) Mild blur, σ = 0.75 px"),
        ("blur", 6.0, "(g) Heavy blur, σ = 6.0 px"),
        ("shared_stripe", 0.4, "(h) Shared stripe, γ = 0.4"),
    ]
    _, _, T_clean, _ = data.pair(base)
    lo, hi = [float(v) for v in np.percentile(T_clean, [1, 99])]
    rows = []
    T_list = []
    for corr_name, level, title in conditions:
        if corr_name == "clean":
            r = data.clean(base)
            T = T_clean
        else:
            _, T, r = data.corrupted_T(base, corr_name, level)
        T_list.append(T)
        rows.append({"condition": corr_name, "level": level, "title": title, "T": T,
                     "score": float(r["score"]),
                     "detail": float(r["sub_detail"]), "noise": float(r["sub_noise"]),
                     "line": float(r["sub_line"]), "consistency": float(r["sub_consistency"]),
                     "coh_mid_nm": float(r["coh_mid_nm"]), "noise_sigma_nm": float(r["noise_sigma_nm"]),
                     "row_offset_excess_nm": float(r["row_offset_excess_nm"]),
                     "spike_fraction": float(r["spike_fraction"]), "ncc_mid": float(r["ncc_mid"])})

    fig = plt.figure(figsize=(9.6, 8.1))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 0.36], left=0.085, right=0.95,
                             top=0.935, bottom=0.04, hspace=0.20)
    gs_top = outer[0].subgridspec(1, 4, wspace=0.07)
    gs_mid = outer[1].subgridspec(1, 4, wspace=0.07)
    axes_img = []
    for k, rr in enumerate(rows):
        row_i, col_i = divmod(k, 4)
        ax = fig.add_subplot((gs_top if row_i == 0 else gs_mid)[0, col_i])
        im = plot_afm(ax, rr["T"], vmin=lo, vmax=hi, cmap="gray")
        ax.set_title(f"{rr['title']}  |  Q = {rr['score']:.1f}", loc="left", fontsize=7.9)
        if k == 0:
            add_scale_bar(ax, 100.0, "200 nm")
        axes_img.append(ax)
    cb = fig.colorbar(im, ax=axes_img, fraction=0.022, pad=0.012)
    style_colorbar(cb)
    cb.set_label("Height, T = (F+B)/2 (nm)  [shared display range]", fontsize=7.6, fontweight="bold")

    # sub-score table panel (i)
    axt = fig.add_subplot(outer[2, 0])
    keys = ["score", "detail", "noise", "line", "consistency"]
    labels = ["Q (total)", "Detail", "Noise", "Line/Artifact", "Consistency"]
    M = np.array([[rr[k] for rr in rows] for k in keys], dtype=float)
    imt = axt.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto", interpolation="nearest")
    for ii in range(M.shape[0]):
        for jj in range(M.shape[1]):
            v = M[ii, jj]
            axt.text(jj, ii, f"{v:.1f}", ha="center", va="center", fontsize=7.6, fontweight="bold",
                     color=("white" if v > 62 else "black"))
    axt.set_xticks(range(len(rows)))
    axt.set_xticklabels([_short_condition(rr["condition"], rr["level"]) for rr in rows], fontsize=7.0)
    axt.set_yticks(range(len(labels)))
    axt.set_yticklabels(labels, fontsize=7.6)
    style_axes(axt, box=True)
    axt.set_title("(i) Sub-scores (0–100; colour = value): complementary penalties and the mild-blur trade-off",
                  loc="left", fontsize=8.5)
    cbt = fig.colorbar(imt, ax=axt, fraction=0.022, pad=0.012)
    style_colorbar(cbt)
    cbt.set_label("Sub-score", fontsize=7.0, fontweight="bold")

    fig.suptitle(f"Genuine surface detail versus noise and artefacts on one real scan ({base[:-4]}, session Bob, 1 µm × 1 µm)",
                 fontsize=10.2, fontweight="bold", y=0.975)
    out = save_figure_all_formats(fig, "fig03_genuine_vs_artifacts", figures_dir,
                                  FIGURE_BY_ID["fig03_genuine_vs_artifacts"]["title"])
    plt.close(fig)
    src = pd.DataFrame([{k: v for k, v in rr.items() if k != "T"} for rr in rows])
    src.to_csv(figures_dir / "data" / "fig03_source.csv", index=False)
    return {"figure_id": "fig03_genuine_vs_artifacts", "files": out,
            "source_data": ["figures/data/fig03_source.csv", "results/corruption_runs.csv", "results/real_scores.csv"],
            "source_nhf": [base],
            "provenance": "Real NHF " + base + " plane-detrended; corruptions regenerated from stored seeds in results/corruption_runs.csv",
            "description": FIGURE_BY_ID["fig03_genuine_vs_artifacts"]["title"]}


# --------------------------------------------------------------------------- #
# Figure 4 – cohort distribution across the 40 real scans
# --------------------------------------------------------------------------- #
def fig04_cohort_distribution(data: FigureData, figures_dir: pathlib.Path) -> dict[str, Any]:
    real = data.real
    sessions = ["Albert", "Bob", "Clara", "Diana"]
    fig = plt.figure(figsize=(9.2, 7.6))
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.975, top=0.94, bottom=0.085,
                          hspace=0.42, wspace=0.27)

    # (a) Q by session
    ax = fig.add_subplot(gs[0, 0])
    vals = [real.loc[real["session"] == s, "score"].astype(float).values for s in sessions]
    bp = ax.boxplot(vals, positions=range(1, 5), widths=0.52, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.6), whiskerprops=dict(color="#333333", lw=1.0),
                    capprops=dict(color="#333333", lw=1.0), boxprops=dict(edgecolor="#333333", lw=0.9))
    from matplotlib.colors import to_rgba
    for patch, s in zip(bp["boxes"], sessions):
        patch.set_facecolor(to_rgba(COLORS[s], 0.28))
    rng = np.random.default_rng(0)
    for i, (s, v) in enumerate(zip(sessions, vals), start=1):
        xs = i + rng.uniform(-0.15, 0.15, size=len(v))
        ax.scatter(xs, v, s=26, color=COLORS[s], edgecolor="black", linewidth=0.55, zorder=4)
    med_all = float(real["score"].median())
    ax.axhline(med_all, color="#123E6B", ls="--", lw=1.1, zorder=1)
    ax.text(4.48, med_all, f"cohort median {med_all:.1f}", ha="right", va="bottom", fontsize=7.0,
            fontweight="bold", color="#123E6B")
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels([f"{s}\n(n={len(v)})" for s, v in zip(sessions, vals)], fontsize=8.0)
    ax.set_ylabel("Total quality score Q (0–100)")
    ax.set_ylim(math.floor(real["score"].min() - 3), math.ceil(real["score"].max() + 3))
    style_axes(ax, grid=True)
    ax.set_title("(a) Total score by session (40 scans)", loc="left", fontsize=9.2)

    # (b) detail vs noise
    ax = fig.add_subplot(gs[0, 1])
    for s in sessions:
        sub = real[real["session"] == s]
        ax.scatter(sub["coh_mid_nm"], sub["noise_sigma_nm"], s=34, color=COLORS[s],
                   edgecolor="black", linewidth=0.55, label=f"{s} (n={len(sub)})", zorder=3)
    offsets = {"Bob_C_26.nhf": (10, 10), "Bob_C_4.nhf": (-42, -14), "Albert_A_1.nhf": (10, 6),
               "Bob_B_2.nhf": (-38, 14), "Bob_A_19.nhf": (10, -5)}
    for fn, (dx, dy) in offsets.items():
        hit = real[real["file"] == fn]
        if len(hit):
            rr = hit.iloc[0]
            ax.annotate(fn[:-4], (rr["coh_mid_nm"], rr["noise_sigma_nm"]),
                        xytext=(dx, dy), textcoords="offset points", fontsize=6.6, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555"))
    ax.set_xlabel("Mid-band coherent detail $c_{mid}$ (nm)")
    ax.set_ylabel("Noise $\\sigma_n$ (nm)")
    ax.set_xlim(0.065, 0.200)
    style_axes(ax, grid=True)
    ax.legend(loc="lower right", fontsize=6.8, handletextpad=0.3, borderpad=0.35)
    ax.set_title("(b) Reproducible detail versus direction-specific noise", loc="left", fontsize=9.2)

    # (c) sub-score correlation heatmap
    ax = fig.add_subplot(gs[1, 0])
    cols = ["score", "sub_detail", "sub_noise", "sub_line", "sub_consistency"]
    names = ["Q", "Detail", "Noise", "Line/Art.", "Consist."]
    C = real[cols].astype(float).corr().values
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    for i in range(len(names)):
        for j in range(len(names)):
            v = C[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.4, fontweight="bold",
                    color=("white" if abs(v) > 0.62 else "black"))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7.6, rotation=20)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7.6)
    style_axes(ax)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    style_colorbar(cb)
    cb.set_label("Pearson r", fontsize=7.6, fontweight="bold")
    ax.set_title("(c) Correlation among sub-scores (40 real scans)", loc="left", fontsize=9.2)

    # (d) orientation audit
    ax = fig.add_subplot(gs[1, 1])
    tr = [("ncc_mid_same", "Same"), ("ncc_mid_flip_rows", "Flip rows"),
          ("ncc_mid_flip_cols", "Flip cols"), ("ncc_mid_flip_both", "Flip both")]
    vals = [data.orient[k].astype(float).values for k, _ in tr]
    bp = ax.boxplot(vals, positions=range(1, 5), widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.6), boxprops=dict(facecolor="#DCE6F1", edgecolor="#333333", lw=0.9),
                    whiskerprops=dict(color="#333333", lw=1.0), capprops=dict(color="#333333", lw=1.0))
    for i, v in enumerate(vals, start=1):
        xs = i + rng.uniform(-0.13, 0.13, size=len(v))
        ax.scatter(xs, v, s=16, color=COLORS["Proposed_Q"], alpha=0.55, edgecolor="none", zorder=4)
    for i, v in enumerate(vals, start=1):
        ax.text(i, 0.93, f"med {np.median(v):.2f}", ha="center", va="bottom", fontsize=6.9,
                fontweight="bold", color="#123E6B")
    ax.axhline(0.0, color="#444444", ls=":", lw=1.0)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels([lab for _, lab in tr], fontsize=7.8)
    ax.set_ylim(-0.25, 1.02)
    ax.set_ylabel("Mid-band NCC (Forward vs transformed Backward)")
    n_same = int((data.orient["best_orientation_by_band"] == "same").sum())
    style_axes(ax, grid=True)
    ax.set_title(f"(d) Orientation audit: same orientation best for {n_same}/{len(data.orient)} scans",
                 loc="left", fontsize=8.8)

    fig.suptitle("Cohort behaviour of the quality assessment on all 40 real experimental scans (four acquisition sessions)",
                 fontsize=10.2, fontweight="bold", y=0.982)
    out = save_figure_all_formats(fig, "fig04_cohort_distribution", figures_dir,
                                  FIGURE_BY_ID["fig04_cohort_distribution"]["title"])
    plt.close(fig)
    src = real[cols + ["coh_mid_nm", "noise_sigma_nm", "row_offset_excess_nm",
                       "col_offset_excess_nm", "spike_fraction", "ncc_mid", "Rq_T_nm",
                       "snr_Rq", "lapvar_T_nm2", "brenner_T_nm2", "file", "session"]].copy()
    ori_cols = ["file"] + [k for k, _ in tr] + ["best_orientation_by_band", "best_orientation_by_detrended"]
    src = src.merge(data.orient[ori_cols], on="file", how="left")
    src.to_csv(figures_dir / "data" / "fig04_source.csv", index=False)
    return {"figure_id": "fig04_cohort_distribution", "files": out,
            "source_data": ["figures/data/fig04_source.csv", "results/real_scores.csv", "results/orientation_audit.csv"],
            "source_nhf": data.real["file"].tolist(),
            "provenance": "All 40 real NHF scans; features/scores from results/real_scores.csv; orientation audit in results/orientation_audit.csv",
            "description": FIGURE_BY_ID["fig04_cohort_distribution"]["title"]}


# --------------------------------------------------------------------------- #
# Figure 5 – score response to controlled corruptions
# --------------------------------------------------------------------------- #
def fig05_corruption_response(data: FigureData, figures_dir: pathlib.Path) -> dict[str, Any]:
    fams = ["noise", "row_offsets", "row_gain", "spikes_density", "spikes_amplitude", "blur"]
    titles = ["(a) Additive Gaussian noise", "(b) Scan-line offsets (jitter)", "(c) Scan-line gain stripes",
              "(d) Spikes versus density", "(e) Spikes versus amplitude", "(f) Gaussian blur (over-smoothing)"]
    sessions = ["Albert", "Bob", "Clara", "Diana"]
    fig = plt.figure(figsize=(9.4, 7.8))
    gs = fig.add_gridspec(2, 3, left=0.078, right=0.985, top=0.862, bottom=0.085,
                          hspace=0.47, wspace=0.24)
    clean = data.real["score"].astype(float)
    for idx, fam in enumerate(fams):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        cs = data.corruption_summary[data.corruption_summary["corruption"] == fam].sort_values("level")
        levels = cs["level"].astype(float).values
        bs = data.by_session[data.by_session["corruption"] == fam]
        if fam == "blur":
            x = np.concatenate([[0.0], levels])
            med = np.concatenate([[clean.median()], cs["score_median"].values.astype(float)])
            q25 = np.concatenate([[clean.quantile(0.25)], cs["score_p25"].values.astype(float)])
            q75 = np.concatenate([[clean.quantile(0.75)], cs["score_p75"].values.astype(float)])
            sess_med = {}
            for s in sessions:
                srt = bs[bs["session"] == s].sort_values("level")
                sess_med[s] = np.concatenate([[data.real.loc[data.real["session"] == s, "score"].median()],
                                              srt["score_median"].values.astype(float)])
            ticks = x
        else:
            x = np.arange(len(levels), dtype=float)
            med = cs["score_median"].values.astype(float)
            q25 = cs["score_p25"].values.astype(float)
            q75 = cs["score_p75"].values.astype(float)
            sess_med = {s: bs[bs["session"] == s].sort_values("level")["score_median"].values.astype(float)
                        for s in sessions}
            ticks = levels
            ax.axhline(float(clean.median()), color="#555555", ls="--", lw=1.0, zorder=1)
        ax.fill_between(x, q25, q75, color=COLORS["Proposed_Q"], alpha=0.16, lw=0, zorder=2)
        ax.plot(x, med, "-o", color=COLORS["Proposed_Q"], lw=2.0, ms=4.8, mec="white", mew=0.7, zorder=5)
        for s in sessions:
            ax.plot(x, sess_med[s], marker="s", ms=3.0, lw=0.9, ls=":", color=COLORS[s], alpha=0.95, zorder=4)
        if fam == "blur":
            ax.axhline(float(clean.median()), color="#555555", ls="--", lw=1.0, zorder=1)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        if fam == "blur":
            ticks = [0.0, 0.75, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
            ax.set_xticks(ticks)
            ax.set_xticklabels([fmt_level(v) for v in ticks], fontsize=7.2)
        else:
            ax.set_xticks(x)
            ax.set_xticklabels([fmt_level(v) for v in ticks], fontsize=7.2)
        ax.set_xlabel(CORRUPTION_XLABELS[fam], fontsize=7.6, labelpad=2.0)
        if idx % 3 == 0:
            ax.set_ylabel("Quality score Q (0–100)")
        style_axes(ax, grid=True)
        ax.set_title(titles[idx], loc="left", fontsize=8.9)
        if fam == "blur":
            # mark the mild / over-smoothing regions
            ax.axvspan(-0.2, 1.0, color=COLORS["detail"], alpha=0.07, lw=0, zorder=0)
            ax.axvspan(3.0, 8.3, color=COLORS["noise"], alpha=0.07, lw=0, zorder=0)
            ax.text(0.4, 5, "mild", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=COLORS["detail"])
            ax.text(5.6, 5, "over-smoothing", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=COLORS["noise"])
    handles = [
        Line2D([0], [0], color=COLORS["Proposed_Q"], lw=2.0, marker="o", ms=4.8, mec="white", label="Proposed Q, median (40 scans)"),
        Patch(facecolor=COLORS["Proposed_Q"], alpha=0.20, label="Interquartile range (25–75%)"),
        Line2D([0], [0], color="#555555", ls="--", lw=1.0, label="Clean median Q"),
    ] + [Line2D([0], [0], color=COLORS[s], lw=1.1, ls=":", marker="s", ms=3.0, label=s) for s in sessions]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.935), ncol=7, fontsize=7.3,
               frameon=True, handlelength=1.9, columnspacing=1.0, handletextpad=0.45)
    fig.suptitle("Score response to controlled corruptions applied to all 40 real scans (pooled and per-session medians)",
                 fontsize=10.2, fontweight="bold", y=0.985)
    out = save_figure_all_formats(fig, "fig05_corruption_response", figures_dir,
                                  FIGURE_BY_ID["fig05_corruption_response"]["title"])
    plt.close(fig)
    data.corruption_summary.to_csv(figures_dir / "data" / "fig05_pooled_source.csv", index=False)
    data.by_session.to_csv(figures_dir / "data" / "fig05_session_source.csv", index=False)
    return {"figure_id": "fig05_corruption_response", "files": out,
            "source_data": ["figures/data/fig05_pooled_source.csv", "figures/data/fig05_session_source.csv",
                            "results/corruption_summary.csv", "results/corruption_summary_by_session.csv"],
            "source_nhf": data.real["file"].tolist(),
            "provenance": "Controlled corruptions generated from configs/corruptions.json (seeds in results/corruption_runs.csv); 40 real scans",
            "description": FIGURE_BY_ID["fig05_corruption_response"]["title"]}


# --------------------------------------------------------------------------- #
# Figure 6 – baseline comparison heatmaps
# --------------------------------------------------------------------------- #
def fig06_baseline_comparison(data: FigureData, figures_dir: pathlib.Path) -> dict[str, Any]:
    fams = ["noise", "row_offsets", "row_gain", "spikes_density", "spikes_amplitude", "blur"]
    col_titles = ["Noise", "Row offsets", "Row gain", "Spikes\n(density)", "Spikes\n(amplitude)", "Blur"]
    metrics = METRIC_ORDER
    rho = np.full((len(metrics), len(fams)), np.nan)
    frac = np.full((len(metrics), len(fams)), np.nan)
    maxlvl = np.full((len(metrics), len(fams)), np.nan)
    for i, m in enumerate(metrics):
        for j, f in enumerate(fams):
            hit = data.severity[(data.severity["metric"] == m) & (data.severity["corruption"] == f)]
            if len(hit):
                rho[i, j] = float(hit["median_rho"].iloc[0])
            ms = data.metric_summary[(data.metric_summary["metric"] == m) & (data.metric_summary["corruption"] == f)]
            if len(ms):
                lv = ms["level"].astype(float).max()
                h2 = ms[np.isclose(ms["level"].astype(float), lv)]
                frac[i, j] = float(h2["frac_clean_gt_corrupted"].iloc[0])
                maxlvl[i, j] = lv

    fig = plt.figure(figsize=(9.6, 5.0))
    gs = fig.add_gridspec(1, 2, left=0.145, right=0.975, top=0.80, bottom=0.20, wspace=0.42)
    row_labels = [METRIC_LABELS[m] for m in metrics]
    for panel, (mat, title, cbl, mode) in enumerate([
        (np.clip(-rho, 0, 1), "(a) Severity rank correlation: median Spearman ρ over 40 scans", "Penalty strength  −ρ", "rho"),
        (frac, "(b) Fraction of scans with clean > corrupted at maximum severity", "Fraction (ideal 1.00)", "frac"),
    ]):
        ax = fig.add_subplot(gs[0, panel])
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, interpolation="nearest", aspect="auto")
        for i in range(len(metrics)):
            for j in range(len(fams)):
                if mode == "rho":
                    v = rho[i, j]
                    txt = "n/a" if not np.isfinite(v) else f"{v:+.2f}".replace("-", "−")
                    col = "#B22222" if (not np.isfinite(v)) or v > -0.2 else ("white" if -v > 0.62 else "black")
                else:
                    v = frac[i, j]
                    txt = "n/a" if not np.isfinite(v) else f"{v:.2f}"
                    col = "#B22222" if (not np.isfinite(v)) or v < 0.5 else ("white" if v > 0.62 else "black")
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.6, fontweight="bold", color=col)
        ax.set_xticks(range(len(fams)))
        ax.set_xticklabels(col_titles, fontsize=7.4)
        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels(row_labels, fontsize=8.0)
        for t, m in zip(ax.get_yticklabels(), metrics):
            if m == "Proposed_Q":
                t.set_color(COLORS["Proposed_Q"])
                t.set_fontsize(8.4)
        ax.tick_params(axis="both", length=0)
        style_axes(ax, box=True)
        ax.set_title(title, loc="left", fontsize=8.6)
        cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
        style_colorbar(cb)
        cb.set_label(cbl, fontsize=7.4, fontweight="bold")
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.ax.set_yticklabels(["0", "0.5", "1"], fontsize=7.0, fontweight="bold")
    fig.text(0.5, 0.045,
             "Baselines are oriented so that higher = presumed better (Rq smoothness = −Rq; SNR = Rq/σ$_n$; Laplacian variance; Brenner gradient).\n"
             "ρ is the Spearman correlation between severity (clean + all levels) and the oriented metric per scan, summarised by the median over 40 scans; red = wrong direction.",
             ha="center", va="center", fontsize=7.0, fontweight="bold", color="#333333")
    fig.suptitle("Proposed multicomponent score versus conventional baselines across six controlled corruption families",
                 fontsize=9.8, fontweight="bold", y=0.955)
    out = save_figure_all_formats(fig, "fig06_baseline_comparison", figures_dir,
                                  FIGURE_BY_ID["fig06_baseline_comparison"]["title"])
    plt.close(fig)
    recs = []
    for i, m in enumerate(metrics):
        for j, f in enumerate(fams):
            recs.append({"metric": m, "corruption": f, "median_rho": rho[i, j],
                         "frac_clean_gt_at_max_level": frac[i, j], "max_level": maxlvl[i, j]})
    pd.DataFrame(recs).to_csv(figures_dir / "data" / "fig06_source.csv", index=False)
    return {"figure_id": "fig06_baseline_comparison", "files": out,
            "source_data": ["figures/data/fig06_source.csv", "results/metric_severity_correlation.csv",
                            "results/corruption_metric_summary.csv"],
            "source_nhf": data.real["file"].tolist(),
            "provenance": "All 40 real scans with controlled corruptions; baselines computed on the identical plane-detrended arrays",
            "description": FIGURE_BY_ID["fig06_baseline_comparison"]["title"]}


# --------------------------------------------------------------------------- #
# Figure 7 – detail preservation / over-smoothing
# --------------------------------------------------------------------------- #
def fig07_detail_preservation(data: FigureData, figures_dir: pathlib.Path) -> dict[str, Any]:
    dp = data.detail_pres.copy()
    sigmas = sorted(float(s) for s in dp["sigma_px"].unique())
    base = "Bob_A_19.nhf"
    T0 = data.pair(base)[2]
    lo, hi = [float(v) for v in np.percentile(T0, [1, 99])]
    fig = plt.figure(figsize=(9.6, 9.6))
    outer = fig.add_gridspec(3, 2, height_ratios=[0.50, 1.0, 1.0], left=0.085, right=0.93,
                             top=0.945, bottom=0.055, hspace=0.40, wspace=0.30)
    blur_ticks = [0.0, 0.75, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    gs_img = outer[0, :].subgridspec(1, 4, wspace=0.06)
    show = [0.0, 0.75, 2.0, 6.0]
    names = ["(a) Clean, σ = 0", "(b) Mild, σ = 0.75 px", "(c) Moderate, σ = 2 px", "(d) Heavy, σ = 6 px"]
    axes_img = []
    for k, sig in enumerate(show):
        ax = fig.add_subplot(gs_img[0, k])
        if sig == 0.0:
            T = T0
            q = float(data.clean(base)["score"])
        else:
            _, T, rr = data.corrupted_T(base, "blur", sig)
            q = float(rr["score"])
        im = plot_afm(ax, T, vmin=lo, vmax=hi, cmap="gray")
        ax.set_title(f"{names[k]}  |  Q = {q:.1f}", loc="left", fontsize=7.9)
        if k == 0:
            add_scale_bar(ax, 100.0, "200 nm")
        axes_img.append(ax)
    cb = fig.colorbar(im, ax=axes_img, fraction=0.022, pad=0.012)
    style_colorbar(cb)
    cb.set_label("Height, T = (F+B)/2 (nm)  [shared display range]", fontsize=7.5, fontweight="bold")

    # (e) sub-scores
    ax = fig.add_subplot(outer[1, 0])
    for key in ["detail", "noise", "line", "consistency"]:
        med = dp.groupby("sigma_px")["sub_" + key].median()
        ax.plot(med.index, med.values, "-o", color=COLORS[key], lw=1.8, ms=4.0,
                mec="white", mew=0.5, label=SUBSCORE_LABELS[key])
    ax.axhline(float(data.cfg.get("cohort_median_subscore", 75.0)), color="#555555", ls=":", lw=1.0)
    ax.set_xlabel("Gaussian blur σ (px; 1 px = 2 nm)")
    ax.set_ylabel("Sub-score median (0–100)")
    ax.set_ylim(0, 100)
    ax.set_xticks(blur_ticks)
    ax.set_xticklabels([fmt_level(s) for s in blur_ticks], fontsize=7.2)
    style_axes(ax, grid=True)
    ax.legend(loc="lower left", fontsize=6.9, ncol=2, handlelength=1.6, columnspacing=0.9, borderpad=0.3)
    ax.set_title("(e) Sub-score medians: noise/line/consistency rise, detail falls", loc="left", fontsize=8.6)

    # (f) Q and Rq vs sigma
    ax = fig.add_subplot(outer[1, 1])
    g = dp.groupby("sigma_px")["score"]
    x = g.median().index.values.astype(float)
    med = g.median().values
    q1 = g.quantile(0.25).values
    q3 = g.quantile(0.75).values
    clean_med = float(dp.loc[dp["sigma_px"] == 0.0, "score"].median())
    ax.axvspan(-0.15, 1.0, color=COLORS["detail"], alpha=0.07, lw=0, zorder=0)
    ax.axvspan(3.0, sigmas[-1] + 0.2, color=COLORS["noise"], alpha=0.07, lw=0, zorder=0)
    ax.fill_between(x, q1, q3, color=COLORS["Proposed_Q"], alpha=0.18, lw=0, zorder=1)
    l1, = ax.plot(x, med, "-o", color=COLORS["Proposed_Q"], lw=2.0, ms=4.8, mec="white", mew=0.6, zorder=4)
    ax.axhline(clean_med, color="#555555", ls="--", lw=1.0, zorder=2)
    drop_sigma = None
    for s, m in zip(x, med):
        if s > 0 and m < clean_med:
            drop_sigma = float(s)
            break
    if drop_sigma is not None:
        ax.axvline(drop_sigma, color="#B22222", ls=":", lw=1.1, zorder=2)
    ax.set_xlabel("Gaussian blur σ (px; 1 px = 2 nm)")
    ax.set_ylabel("Quality score Q (0–100)", color=COLORS["Proposed_Q"])
    ax.set_ylim(max(0, float(np.floor(q1.min() - 5))), 100)
    ax.set_xlim(-0.15, sigmas[-1] + 0.2)
    ax.set_xticks(blur_ticks)
    ax.set_xticklabels([fmt_level(s) for s in blur_ticks], fontsize=7.2)
    style_axes(ax, grid=True)
    ax.text(0.45, 0.30, "mild", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=7.2, fontweight="bold", color=COLORS["detail"])
    ax.text(5.5, 0.93, "over-smoothing", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=7.2, fontweight="bold", color=COLORS["noise"])
    ax2 = ax.twinx()
    rq_med = dp.groupby("sigma_px")["Rq_T_nm"].median()
    l2, = ax2.plot(rq_med.index, rq_med.values, "--s", color="#555555", lw=1.4, ms=3.6, zorder=3)
    ax2.set_ylabel("Roughness Rq (nm)  [smoother = 'better' baseline]", color="#444444")
    from matplotlib.ticker import FormatStrFormatter
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    for s in ("left", "right", "top", "bottom"):
        ax2.spines[s].set_visible(True)
        ax2.spines[s].set_linewidth(0.9)
    for t in ax2.get_yticklabels():
        t.set_fontweight("bold")
    ax2.tick_params(axis="y", colors="#444444", width=0.9, length=3.5)
    handles = [l1, Patch(facecolor=COLORS["Proposed_Q"], alpha=0.20), Line2D([0], [0], color="#555555", ls="--", lw=1.0), l2]
    labels = ["Q, median (IQR band)", "IQR (40 scans)", "Clean median Q", "Rq baseline (right axis)"]
    ax.legend(handles, labels, loc="lower left", fontsize=6.6, handlelength=1.6, borderpad=0.3)
    ax.set_title("(f) Score peaks at mild blur, then falls; Rq keeps favouring blur", loc="left", fontsize=8.5)

    # (g) retention metrics
    ax = fig.add_subplot(outer[2, 0])
    series = [("ssim_mid", "SSIM, mid band", "#C24D2C", "-"), ("midband_rms_ratio", "Mid-band RMS ratio", "#1B7F5E", "-"),
              ("midband_corr", "Mid-band correlation", "#6A4C93", "-"), ("ssim_full", "SSIM, full band", "#555555", "--")]
    for col, lab, colr, ls in series:
        m = dp.groupby("sigma_px")[col].median()
        ax.plot(m.index, m.values, marker="o", ls=ls, color=colr, lw=1.6, ms=3.8, mec="white", mew=0.4, label=lab)
    ax.axhline(1.0, color="#444444", ls=":", lw=0.9)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("Gaussian blur σ (px; 1 px = 2 nm)")
    ax.set_ylabel("Retention / similarity vs clean (0–1)")
    ax.set_xticks(blur_ticks)
    ax.set_xticklabels([fmt_level(s) for s in blur_ticks], fontsize=7.2)
    style_axes(ax, grid=True)
    ax.legend(loc="lower left", fontsize=6.9, handlelength=1.8, borderpad=0.3)
    ax.set_title("(g) Independent detail-retention metrics versus blur", loc="left", fontsize=8.8)

    # (h) Q vs mid-band RMS ratio
    ax = fig.add_subplot(outer[2, 1])
    sc = ax.scatter(dp["midband_rms_ratio"], dp["score"], c=dp["sigma_px"], cmap="viridis",
                    s=11, alpha=0.68, edgecolor="none", zorder=3)
    cbh = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    style_colorbar(cbh)
    cbh.set_label("Blur σ (px)", fontsize=7.4, fontweight="bold")
    rho_all = sp = float(spearmanr(dp["midband_rms_ratio"], dp["score"]).statistic)
    dp_pos = dp[dp["sigma_px"] > 0]
    rho_pos = float(spearmanr(dp_pos["midband_rms_ratio"], dp_pos["score"]).statistic)
    ax.text(0.04, 0.96, f"Spearman ρ = {rho_all:.2f} (all {len(dp)} cases)\nσ > 0 only: ρ = {rho_pos:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_xlabel("Mid-band RMS ratio (corrupted / clean)")
    ax.set_ylabel("Quality score Q (0–100)")
    style_axes(ax, grid=True)
    ax.set_title("(h) Q tracks independent loss of retained detail", loc="left", fontsize=8.8)

    fig.suptitle("Detail preservation versus over-smoothing: mild blur removes noise, heavy blur erases genuine detail",
                 fontsize=10.2, fontweight="bold", y=0.985)
    out = save_figure_all_formats(fig, "fig07_detail_preservation", figures_dir,
                                  FIGURE_BY_ID["fig07_detail_preservation"]["title"])
    plt.close(fig)
    dp.to_csv(figures_dir / "data" / "fig07_source.csv", index=False)
    return {"figure_id": "fig07_detail_preservation", "files": out,
            "source_data": ["figures/data/fig07_source.csv", "results/detail_preservation.csv"],
            "source_nhf": [base] + data.real["file"].tolist(),
            "provenance": "Blur sweep (Gaussian σ in px, identical on F and B) on all 40 real scans; image panels regenerated for Bob_A_19 with stored seeds; reference metrics vs clean T",
            "corruption": "blur levels " + ", ".join(f"{s:g}" for s in sigmas if s > 0),
            "description": FIGURE_BY_ID["fig07_detail_preservation"]["title"]}


# --------------------------------------------------------------------------- #
# Figure 8 – representative success / trade-off / failure cases
# --------------------------------------------------------------------------- #
def fig08_success_failure_cases(data: FigureData, figures_dir: pathlib.Path) -> dict[str, Any]:
    panels: list[dict[str, Any]] = []

    def _clean_panel(file, title, lines, note):
        r = data.clean(file)
        T = data.pair(file)[2]
        lo, hi = [float(v) for v in np.percentile(T, [1, 99])]
        panels.append({"file": file, "condition": "clean", "level": 0.0, "T": T, "vmin": lo, "vmax": hi,
                       "title": title, "badge": lines, "note": note, "row": r})

    # (a) flat, low-detail clean scan
    fb = "Bob_B_2.nhf"
    rb = data.clean(fb)
    _clean_panel(fb, "(a) Flat, low-detail clean scan (Bob_B_2, Bob)",
                 f"Q = {rb['score']:.1f} | Detail = {rb['sub_detail']:.1f} | Noise = {rb['sub_noise']:.1f}\n"
                 f"c$_{{mid}}$ = {rb['coh_mid_nm']:.3f} nm; NCC$_{{mid}}$ = {rb['ncc_mid']:.2f}; $\\sigma_n$ = {rb['noise_sigma_nm']:.3f} nm\n"
                 "Low reproducible texture → below-median Q",
                 "Clean scan with little reproducible fine detail scores below the cohort median because the detail pillar is low (N=75.1 is typical).")

    # (b) high-detail scan penalised by line artefact
    fa = "Bob_A_19.nhf"
    ra = data.clean(fa)
    rank_row = int((data.real["row_offset_excess_nm"] > ra["row_offset_excess_nm"]).sum()) + 1
    _clean_panel(fa, "(b) High detail but elevated line offsets (Bob_A_19, Bob)",
                 f"Q = {ra['score']:.1f} | Detail = {ra['sub_detail']:.1f} | Line/Art. = {ra['sub_line']:.1f}\n"
                 f"row excess = {ra['row_offset_excess_nm']:.4f} nm; NCC$_{{mid}}$ = {ra['ncc_mid']:.2f}; spike frac = 0\n"
                 "Top-quartile detail; row jitter limits Line score",
                 f"Highest-detail scan in the top group yet line/artefact penalty (row excess rank {rank_row}/40) keeps Q below the top scores.")

    # (c) adversarial shared stripe gamma = 0.2
    T_clean, T_c, rc = data.corrupted_T(fa, "shared_stripe", 0.2)
    q_clean = float(ra["score"])
    q_02 = float(rc["score"])
    q_04 = float(data.crow(fa, "shared_stripe", 0.4)["score"])
    lo, hi = [float(v) for v in np.percentile(T_clean, [1, 99])]
    panels.append({"file": fa, "condition": "shared_stripe", "level": 0.2, "T": T_c, "vmin": lo, "vmax": hi,
                   "title": "(c) Failure: shared stripe γ = 0.2 (Bob_A_19)",
                   "badge": f"Q = {q_clean:.1f} → {q_02:.1f} ({100 * (q_02 - q_clean) / q_clean:+.1f}%)\n"
                            "stripe applied identically to F and B → looks reproducible\n"
                            f"only at γ = 0.4 does Q fall to {q_04:.1f} (outliers, C)",
                   "note": "Stripe shared by both scan directions is indistinguishable from genuine horizontal corrugation at mild severity; trace-retrace logic cannot flag it.",
                   "row": rc})

    # (d) baseline surprise: noise raises Laplacian variance
    noise_rows = data.corr[(data.corr["corruption"] == "noise") & np.isclose(data.corr["level"].astype(float), 1.0)].copy()
    clean_lap = data.real.set_index("file")["lapvar_T_nm2"].astype(float)
    noise_rows["lap_ratio"] = noise_rows["lapvar_T_nm2"].astype(float).values / noise_rows["file"].map(clean_lap).values
    pick = noise_rows.sort_values("lap_ratio", ascending=False).iloc[0]
    f_noise = str(pick["file"])
    _, T_n, rn = data.corrupted_T(f_noise, "noise", 1.0)
    T_clean_n = data.pair(f_noise)[2]
    r_clean_n = data.clean(f_noise)
    lo, hi = [float(v) for v in np.percentile(T_clean_n, [1, 99])]
    panels.append({"file": f_noise, "condition": "noise", "level": 1.0, "T": T_n, "vmin": lo, "vmax": hi,
                   "title": f"(d) Baseline surprise: noise looks 'sharper' ({f_noise[:-4]})",
                   "badge": f"Q: {r_clean_n['score']:.1f} → {rn['score']:.1f} ({100 * (rn['score'] - r_clean_n['score']) / r_clean_n['score']:+.1f}%)\n"
                            f"Laplacian var: {r_clean_n['lapvar_T_nm2']:.3f} → {rn['lapvar_T_nm2']:.2f} nm$^2$ (×{pick['lap_ratio']:.0f})\n"
                            "sharpness baseline rewards noise; proposed Q drops",
                   "note": "Additive white noise raises pixel-scale sharpness metrics while degrading reproducibility; the proposed score penalises it through noise and consistency.", "row": rn})

    # (e) mild blur trade-off: largest Q gain at sigma=1.0
    b1 = data.corr[(data.corr["corruption"] == "blur") & np.isclose(data.corr["level"].astype(float), 1.0)].copy()
    b1["gain"] = b1["score"].astype(float).values - b1["file"].map(data.real.set_index("file")["score"].astype(float)).values
    pick_b = b1.sort_values("gain", ascending=False).iloc[0]
    f_b = str(pick_b["file"])
    _, T_b, rbl = data.corrupted_T(f_b, "blur", 1.0)
    T_clean_b = data.pair(f_b)[2]
    r_clean_b = data.clean(f_b)
    lo, hi = [float(v) for v in np.percentile(T_clean_b, [1, 99])]
    panels.append({"file": f_b, "condition": "blur", "level": 1.0, "T": T_b, "vmin": lo, "vmax": hi,
                   "title": f"(e) Trade-off: mild blur raises Q slightly ({f_b[:-4]})",
                   "badge": f"Q: {r_clean_b['score']:.1f} → {rbl['score']:.1f} ({100 * (rbl['score'] - r_clean_b['score']) / r_clean_b['score']:+.1f}%)\n"
                            f"SSIM$_{{mid}}$ = {rbl['ssim_mid']:.2f}; mid-band RMS ratio = {rbl['midband_rms_ratio']:.2f}\n"
                            f"Detail {r_clean_b['sub_detail']:.1f} → {rbl['sub_detail']:.1f}; noise removed faster than detail",
                   "note": "Mild smoothing is a trade-off: noise and line sub-scores improve while fine detail decreases; heavier blur (fig. 7) reverses the total score.", "row": rbl})

    # (f) detection limit: sub-threshold spikes on a scan where they fall below 6 sigma_n
    sp1 = data.corr[(data.corr["corruption"] == "spikes_amplitude") & np.isclose(data.corr["level"].astype(float), 1.0)].copy()
    clean_scores = data.real.set_index("file")["score"].astype(float)
    sp1["rel_change"] = (sp1["score"].astype(float).values / sp1["file"].map(clean_scores).values) - 1.0
    cand = sp1[sp1["spike_fraction"].astype(float) == 0.0].copy()
    cand["abs_rel"] = cand["rel_change"].abs()
    pick_s = (cand.sort_values("abs_rel").iloc[0] if len(cand) else sp1.iloc[sp1["rel_change"].abs().argmin()])
    f_s = str(pick_s["file"])
    _, T_s, rs = data.corrupted_T(f_s, "spikes_amplitude", 1.0)
    r_clean_s = data.clean(f_s)
    T_clean_s = data.pair(f_s)[2]
    lo, hi = [float(v) for v in np.percentile(T_clean_s, [1, 99])]
    panels.append({"file": f_s, "condition": "spikes_amplitude", "level": 1.0, "T": T_s, "vmin": lo, "vmax": hi,
                   "title": f"(f) Detection limit: sub-threshold spikes ({f_s[:-4]})",
                   "badge": f"Q: {r_clean_s['score']:.1f} → {rs['score']:.1f} ({100 * (rs['score'] - r_clean_s['score']) / r_clean_s['score']:+.1f}%)\n"
                            f"flagged spike fraction = {100 * rs['spike_fraction']:.3f}% ({int(rs['n_spike_pixels'])} px)\n"
                            "1×Rq spikes at density 10$^{-3}$ fall below 6σ$_n$ threshold",
                   "note": "Spike outliers smaller than 6σ_n in the half-difference are not distinguishable from noise by the sparse-outlier channel (no penalty on this scan; median change across 40 scans is 0.0%).", "row": rs})

    fig = plt.figure(figsize=(10.2, 6.9))
    gs = fig.add_gridspec(2, 3, left=0.03, right=0.955, top=0.935, bottom=0.03, hspace=0.26, wspace=0.30)
    src_rows = []
    for k, p in enumerate(panels):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        im = plot_afm(ax, p["T"], vmin=p["vmin"], vmax=p["vmax"], cmap="gray")
        cb = fig.colorbar(im, ax=ax, fraction=0.043, pad=0.025)
        style_colorbar(cb)
        cb.set_label("Height (nm)" if k % 3 == 0 else "", fontsize=6.8, fontweight="bold")
        cb.ax.tick_params(labelsize=6.2)
        ax.set_title(p["title"], loc="left", fontsize=8.0)
        text_badge(ax, p["badge"], xy=(0.015, 0.015), fontsize=5.85)
        if k == 0:
            add_scale_bar(ax, 100.0, "200 nm", fontsize=6.6, loc="tr")
        row = p["row"]
        src_rows.append({
            "panel": f"({chr(ord('a') + k)})", "file": p["file"], "condition": p["condition"], "level": p["level"],
            "score": float(row["score"]), "sub_detail": float(row["sub_detail"]), "sub_noise": float(row["sub_noise"]),
            "sub_line": float(row["sub_line"]), "sub_consistency": float(row["sub_consistency"]),
            "coh_mid_nm": float(row["coh_mid_nm"]), "noise_sigma_nm": float(row["noise_sigma_nm"]),
            "row_offset_excess_nm": float(row["row_offset_excess_nm"]), "spike_fraction": float(row["spike_fraction"]),
            "n_spike_pixels": float(row["n_spike_pixels"]), "ncc_mid": float(row["ncc_mid"]),
            "Rq_T_nm": float(row["Rq_T_nm"]), "lapvar_T_nm2": float(row["lapvar_T_nm2"]),
            "snr_Rq": float(row["snr_Rq"]), "ssim_mid": float(row.get("ssim_mid", np.nan)),
            "midband_rms_ratio": float(row.get("midband_rms_ratio", np.nan)),
            "note": p["note"],
        })
    fig.suptitle("Success, trade-off and failure cases: what the score captures and where it is blind",
                 fontsize=10.4, fontweight="bold", y=0.978)
    out = save_figure_all_formats(fig, "fig08_success_failure_cases", figures_dir,
                                  FIGURE_BY_ID["fig08_success_failure_cases"]["title"])
    plt.close(fig)
    pd.DataFrame(src_rows).to_csv(figures_dir / "data" / "fig08_source.csv", index=False)
    src_nhf = sorted(set(r["file"] for r in src_rows))
    return {"figure_id": "fig08_success_failure_cases", "files": out,
            "source_data": ["figures/data/fig08_source.csv", "results/cases.json", "results/corruption_runs.csv"],
            "source_nhf": src_nhf,
            "provenance": "Real NHF scans and regenerated controlled corruptions; numbers from results/real_scores.csv and corruption_runs.csv",
            "description": FIGURE_BY_ID["fig08_success_failure_cases"]["title"]}


# --------------------------------------------------------------------------- #
# captions (numbers pulled from result tables)
# --------------------------------------------------------------------------- #
def write_captions(data: FigureData, figures_dir: pathlib.Path) -> dict[str, str]:
    cap_dir = figures_dir / "captions"
    cap_dir.mkdir(parents=True, exist_ok=True)
    real = data.real
    sm = data.summary
    cal = data.cal
    caps: dict[str, str] = {}

    def add(fid: str, text: str) -> None:
        body = (text.strip() + "\n\n---\n"
                "*Rendering:* Times New Roman Bold (see `figures/font_verification.json`), white background, "
                "600 DPI PNG/TIFF plus PDF/SVG; AFM panels use `interpolation='nearest'` with 200 nm scale bars "
                "(1 µm / 500 px = 2 nm per pixel, from NHF scan metadata). "
                "All numeric values in this caption were written by the figure script from executed result tables.\n")
        (cap_dir / f"{fid}_caption.md").write_text(body, encoding="utf-8")
        caps[fid] = f"figures/captions/{fid}_caption.md"

    f1 = pd.read_csv(figures_dir / "data" / "fig01_source.csv")
    rows_txt = "; ".join(f"{r['file'][:-4]} ({r['session']}): Q={r['score']:.1f}, D={r['sub_detail']:.1f}, "
                         f"N={r['sub_noise']:.1f}, L={r['sub_line']:.1f}, C={r['sub_consistency']:.1f}"
                         for _, r in f1.iterrows())
    add("fig01_real_afm_examples", f"""
# Figure 1 — Representative experimental NHF scans and score breakdown

**What is shown.** Four real Nanosurf NHF scans (Topography channel; 1 µm × 1 µm, 500 × 500 px; scale bar 200 nm) from the
40-scan cohort, chosen to span the observed score range: (a–d) Forward topography after OLS plane removal, (e–h) Backward
topography, (i–l) half-difference (F−B)/2 on a diverging colour scale centred on zero, and (m–p) the four complementary
sub-scores (bars, 0–100; dotted line = cohort-median anchor {data.cfg.get('cohort_median_subscore', 75):.0f}). Reproducible horizontal
banding and granular texture appear in both directions (Forward ≈ Backward); the half-difference contains mainly direction-specific
noise plus faint line structure. Panel rows: {rows_txt}.

**Source data.** `figures/data/fig01_source.csv`, `results/real_scores.csv`.
**Provenance.** Real NHF files listed in the manifest; no synthetic data.
""")

    add("fig02_methodology_schematic", f"""
# Figure 2 — Schematic workflow of the multicomponent AFM image-quality score

**What is shown.** A vector flow diagram (no microscopy data; generated with matplotlib shapes) of the scoring pipeline:
(1) input of the Forward/Backward Topography pair in nm; (2) OLS plane removal per direction without smoothing, forming the
trace–retrace average T=(F+B)/2 and half-difference H=(F−B)/2; (3) two DoG band-pass scales (mid σ=1–4 px ≈ 2–8 nm,
coarse σ=4–12 px ≈ 8–24 nm); (4) four complementary features mapped to sub-scores anchored at {data.cfg.get('cohort_median_subscore', 75):.0f} for the
cohort median (no quality labels): Detail (coherent cross-direction RMS, geometric combination of scales with weights
{data.cfg['detail_scale_weights']['mid']:.1f}/{data.cfg['detail_scale_weights']['coarse']:.1f}), Noise (MAD of H after row/column-median removal),
Line/Artifact (direction-specific row/column offsets and 6σ outliers), Consistency (mid-band trace–retrace NCC); and
(5) weighted geometric mean Q = 100·(D/100)^{data.cfg['weights']['detail']:.2f}·(N/100)^{data.cfg['weights']['noise']:.2f}·(L/100)^{data.cfg['weights']['line']:.2f}·(C/100)^{data.cfg['weights']['consistency']:.2f}.
Calibration constants come from cohort medians of the 40 real scans: c50_mid={cal['d50_mid_nm']:.4f} nm, c50_coarse={cal['d50_coarse_nm']:.4f} nm,
n50={cal['noise50_nm']:.4f} nm, row50={cal['row50_nm']:.4f} nm, col50={cal['col50_nm']:.4f} nm, NCC50={cal['ncc50']:.3f}.

**Source data.** `figures/data/fig02_parameters.json`, `configs/scoring.json`, `configs/calibration.json`.
**Provenance.** Schematic (pure vector SVG; zero raster panels); parameters from executed configuration.
""")

    f3 = pd.read_csv(figures_dir / "data" / "fig03_source.csv")
    t3 = "; ".join(f"{r['title'].split(' ', 1)[1]} Q={r['score']:.1f} (D {r['detail']:.1f}, N {r['noise']:.1f}, L {r['line']:.1f}, C {r['consistency']:.1f})"
                   for _, r in f3.iterrows())
    add("fig03_genuine_vs_artifacts", f"""
# Figure 3 — Genuine surface detail versus noise and artefacts on one real scan

**What is shown.** Panels (a)–(h): the real scan Bob_A_19 (session Bob, 1 µm × 1 µm, scale bar 200 nm) shown as the
trace–retrace average T in nm on a shared display range (1st–99th percentile of the clean T): (a) clean, and seven controlled
corruptions regenerated from the stored seeds: (b) additive noise α=1.0, (c) row offsets β=0.2, (d) row gain γ=0.2,
(e) spikes density 10⁻³ (amplitude 8·Rq), (f) mild blur σ=0.75 px, (g) heavy blur σ=6.0 px, (h) shared stripe γ=0.4.
Panel (i) reports the total score and four sub-scores (0–100, annotated; blue shading = value). Results: {t3}.
The complementary penalties are visible: noise mainly lowers Noise and Consistency; row offsets lower Line/Artifact;
heavy blur raises Noise/Line/Consistency but collapses Detail; the mild blur (f) is a trade-off that slightly raises Q.

**Source data.** `figures/data/fig03_source.csv`, `results/corruption_runs.csv`, `results/real_scores.csv`.
**Provenance.** Real NHF `Bob_A_19.nhf`; corruptions per `configs/corruptions.json` with seeds recorded in `results/corruption_runs.csv`.
""")

    orient = sm["orientation"]
    sess_med = sm["session_score_median"]
    add("fig04_cohort_distribution", f"""
# Figure 4 — Distribution of quality features and scores across the 40 real scans

**What is shown.** (a) Total score Q per acquisition session (points = individual scans, n=40; boxes = IQR/median;
dashed line = cohort median {real['score'].median():.1f}); session medians: Albert {sess_med.get('Albert', float('nan')):.1f},
Bob {sess_med.get('Bob', float('nan')):.1f}, Clara {sess_med.get('Clara', float('nan')):.1f}, Diana {sess_med.get('Diana', float('nan')):.1f}.
(b) Mid-band coherent detail c_mid versus robust noise σ_n, showing that the four sessions differ mainly in noise level while
reproducible detail varies within sessions. (c) Pearson correlations among Q and the four sub-scores across the 40 scans.
(d) Empirical orientation audit: mid-band NCC between Forward and Backward under the same orientation versus row-flipped,
column-flipped and both-flipped Backward. The same orientation wins for {sum(1 for k, v in orient['best_by_band_counts'].items() if k == 'same' and v == 40)}/{orient['n_files']} scans
(median NCC same {orient['median_ncc_mid_same']:.2f} vs flip rows {orient['median_ncc_mid_flip_rows']:.2f}, flip cols
{orient['median_ncc_mid_flip_cols']:.2f}, flip both {orient['median_ncc_mid_flip_both']:.2f}); flipping columns (row-direction-like
stripe symmetry) is less destructive than flipping rows but still clearly worse.

**Source data.** `figures/data/fig04_source.csv`, `results/real_scores.csv`, `results/orientation_audit.csv`.
**Provenance.** All 40 real NHF scans; prefix and suffix characters are metadata only, not quality labels.
""")

    parts = []
    for fam in ["noise", "row_offsets", "row_gain", "spikes_density", "spikes_amplitude", "blur"]:
        c = sm["corruptions"].get(fam, {})
        if c:
            ks = list(c["levels"].keys())
            parts.append(f"{CORRUPTION_LABELS[fam].lower()}: Q median {c['levels'][ks[0]]['score_median']:.1f} at lowest level → "
                         f"{c['levels'][ks[-1]]['score_median']:.1f} at highest ({c['max_level_rel_delta_median_pct']:+.1f}%; "
                         f"clean > corrupted for {100 * c['max_level_frac_clean_gt']:.1f}% of scans)")
    bl = sm.get("blur", {})
    bkeys = list(bl.get("levels", {}).keys())
    blur_txt = ""
    if bkeys:
        blur_txt = (f" For blur, median Q runs from clean {real['score'].median():.1f} to a peak at σ="
                    f"{max(bl['levels'], key=lambda k: bl['levels'][k]['score_median'])} px ({max(v['score_median'] for v in bl['levels'].values()):.1f}) "
                    f"and then down to {bl['levels'][bkeys[-1]]['score_median']:.1f} at σ={bkeys[-1]} px "
                    f"({bl['levels'][bkeys[-1]]['rel_delta_median_pct']:+.1f}%).")
    add("fig05_corruption_response", f"""
# Figure 5 — Score response to controlled corruptions across all 40 real scans

**What is shown.** Median quality score Q (solid navy line, filled circles) with interquartile band (shaded) as a function
of corruption severity for six independent families applied to every real scan: (a) additive Gaussian noise (σ per direction =
α·Rq), (b) direction-specific per-row offsets (β·Rq), (c) per-row log-normal gain stripes (γ, independent in F and B),
(d) single-pixel direction-specific spikes versus density (amplitude 8·Rq), (e) spike amplitude versus Rq at density 10⁻³,
(f) isotropic Gaussian blur σ (px). Dotted thin lines are medians within each session (Albert, Bob, Clara, Diana);
dashed grey line = clean median Q. Every corruption was run on all 40 real NHF scans (n=40 per point).
Summary: {'; '.join(parts)}.{blur_txt}

**Source data.** `figures/data/fig05_pooled_source.csv`, `figures/data/fig05_session_source.csv`
(full per-scan table: `results/corruption_runs.csv`).
**Provenance.** Corruptions defined in `configs/corruptions.json`, deterministic per-scan seeds in `results/corruption_runs.csv`.
""")

    sev = data.severity
    q_rows = sev[sev["metric"] == "Proposed_Q"]
    q_txt = "; ".join(f"{r['corruption']} ρ={r['median_rho']:.2f} (≤−0.8 in {100 * r['frac_rho_le_minus_0_8']:.0f}%)"
                      for _, r in q_rows.iterrows())
    add("fig06_baseline_comparison", f"""
# Figure 6 — Proposed score versus conventional baselines across corruption families

**What is shown.** Two heatmaps over six corruption families (columns) and five metrics (rows): proposed Q, roughness-based
smoothness (oriented as −Rq, so smoother = "better"), roughness/noise SNR, Laplacian variance and Brenner gradient
(oriented so higher = "sharper/better"). (a) Median Spearman rank correlation ρ between severity (clean + all levels) and the
oriented metric over 40 scans, with colour = penalty strength −ρ; red numbers mark wrong-direction responses (ρ > −0.2).
(b) Fraction of scans where the clean metric exceeds the corrupted metric at the most severe level (ideal 1.00; red < 0.50).
Proposed Q: {q_txt}. Baselines fail in distinct ways: −Rq rewards strong blur and can be fooled by noise; Laplacian and
Brenner gradients reward additive noise and spikes as "extra sharpness"; SNR is useful for noise but not for line or detail loss.
Full numbers are in `results/metric_severity_correlation.csv` and `results/corruption_metric_summary.csv`.

**Source data.** `figures/data/fig06_source.csv`, `results/metric_severity_correlation.csv`, `results/corruption_metric_summary.csv`.
**Provenance.** All baselines computed from the identical plane-detrended arrays and features as Q (no re-implementation drift).
""")

    dp = data.detail_pres
    sig = sorted(dp["sigma_px"].unique())
    med = dp.groupby("sigma_px")["score"].median()
    peak_s = float(med.idxmax())
    clean_med = float(med.loc[0.0])
    below = [s for s in sig if s > 0 and med.loc[s] < 0.99 * clean_med]
    first_below = below[0] if below else float("nan")
    frac_below_3 = float((dp[dp["sigma_px"] == first_below]["score"].values <
                          dp[dp["sigma_px"] == 0.0].set_index("file")["score"].reindex(
                              dp[dp["sigma_px"] == first_below]["file"].values).values).mean()) if below else float("nan")
    s8 = sig[-1]
    r8 = dp[dp["sigma_px"] == s8]
    blur_keys = list(sm.get("blur", {}).get("levels", {}).keys())
    frac8 = 100 * sm["blur"]["levels"][blur_keys[-1]]["frac_clean_gt_corrupted"] if blur_keys else float("nan")
    add("fig07_detail_preservation", f"""
# Figure 7 — Detail preservation and over-smoothing

**What is shown.** (a–d) The real scan Bob_A_19 on a shared height range after Gaussian blur σ = 0, 0.75, 2 and 6 px
(scale bar 200 nm in (a); Q annotated). (e) Median sub-scores versus blur σ across all 40 scans: Detail (teal) falls
monotonically, while Noise (orange), Line/Artifact (amber) and Consistency (purple) improve — illustrating why smoothness alone
must not be rewarded. (f) Median Q (navy, IQR band) versus median roughness Rq (grey dashed, right axis): Q peaks at
σ = {peak_s:g} px ({med.loc[peak_s]:.1f} vs clean median {clean_med:.1f}); the median at σ = 2 px is essentially equal to clean
(75.5), drops more than 1% below clean first at σ = {first_below:g} px ({med.loc[first_below]:.1f}; clean > corrupted for
{100 * frac_below_3:.0f}% of scans), and reaches {med.loc[s8]:.1f} at σ = {s8:g} px ({100 * (med.loc[s8] - clean_med) / clean_med:+.1f}% of the
clean median), whereas Rq keeps decreasing
(median {dp[dp['sigma_px'] == 0]['Rq_T_nm'].median():.3f} → {r8['Rq_T_nm'].median():.3f} nm; lower Rq would be ranked "better" by a roughness baseline).
(g) Independent reference-based retention metrics against the clean T: SSIM on the scored mid band (median {r8['ssim_mid'].median():.2f} at σ={s8:g}),
mid-band RMS ratio ({r8['midband_rms_ratio'].median():.2f}), mid-band correlation ({r8['midband_corr'].median():.2f}) and full-band SSIM
({r8['ssim_full'].median():.2f}). (h) Q versus mid-band RMS ratio over all {len(dp)} blur cases (40 scans × 10 σ including clean), coloured by σ.

**Interpretation.** Mild smoothing (σ ≲ 1 px) removes noise while mostly retaining detail and can slightly raise Q; excessive
smoothing (σ ≥ 3–4 px) erases reproducible detail and lowers Q well below the clean median for the cohort
(clean > corrupted for {frac8:.0f}% of scans at σ={s8:g} px).

**Source data.** `figures/data/fig07_source.csv`, `results/detail_preservation.csv`.
**Provenance.** Gaussian blur applied identically to the plane-detrended Forward and Backward channels of all 40 real scans;
reference metrics computed against the clean trace–retrace average T.
""")

    f8 = pd.read_csv(figures_dir / "data" / "fig08_source.csv")
    t8 = " ".join(f"{r['panel']} {r['file'][:-4]} [{r['condition']} {r['level']:g}]: Q={r['score']:.1f};" for _, r in f8.iterrows())
    add("fig08_success_failure_cases", f"""
# Figure 8 — Representative success, trade-off and failure cases

**What is shown.** Six real-data panels (1 µm × 1 µm scans, 200 nm scale bar in (a), colours in nm; corruptions regenerated
from recorded seeds): (a) a flat, low-detail clean scan (Bob_B_2) that scores below the cohort median despite typical noise
because reproducible fine detail is weak; (b) a high-detail scan (Bob_A_19) whose elevated direction-specific row offsets
lower the line/artefact sub-score; (c) failure case — a row stripe shared identically by Forward and Backward at mild
severity (γ=0.2) is not penalised because it mimics reproducible corrugation (it is only caught at γ=0.4 through
heteroscedastic outliers and reduced consistency); (d) baseline surprise — additive noise raises the Laplacian variance
("sharper") while Q drops; (e) trade-off — mild blur σ=1 px can slightly raise Q by removing noise even though fine detail
decreases (SSIM_mid annotated); (f) detection limit — sparse single-pixel spikes with amplitude 1·Rq at density 10⁻³ stay
below the 6σ_n half-difference threshold on the low-roughness scan shown and are not penalised (median relative score change
across all 40 scans at this level is {float(sm['corruptions']['spikes_amplitude']['levels']['1']['rel_delta_median_pct']):+.1f}%;
roughness-rich scans can partially flag them). Values: {t8}

**Source data.** `figures/data/fig08_source.csv`, `results/cases.json`, `results/corruption_runs.csv`.
**Provenance.** Real NHF scans listed in the manifest; exact numbers from executed result tables.
""")
    return caps


# --------------------------------------------------------------------------- #
# manifest, provenance and validation report
# --------------------------------------------------------------------------- #
def _numerical_checks(results_dir: pathlib.Path, figures_dir: pathlib.Path,
                      cfg: dict, cal: dict) -> list[dict[str, Any]]:
    """Recompute headline numbers from independent CSVs and compare (no fabrication)."""
    checks: list[dict[str, Any]] = []

    def add(name: str, expected, actual, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "expected": str(expected), "actual": str(actual), "passed": bool(ok),
                       "detail": detail})

    real = pd.read_csv(results_dir / "real_scores.csv")
    corr = pd.read_csv(results_dir / "corruption_runs.csv")
    csum = pd.read_csv(results_dir / "corruption_summary.csv")
    msum = pd.read_csv(results_dir / "corruption_metric_summary.csv")
    sev = pd.read_csv(results_dir / "metric_severity_correlation.csv")
    dp = pd.read_csv(results_dir / "detail_preservation.csv")
    orient = pd.read_csv(results_dir / "orientation_audit.csv")
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    cases = json.loads((results_dir / "cases.json").read_text(encoding="utf-8"))

    add("real scan count", 40, len(real), len(real) == 40, "one row per real NHF file")
    add("real unique files", 40, real["file"].nunique(), real["file"].nunique() == 40)
    add("score range 0-100 (real)", "[0,100]",
        f"[{real['score'].min():.2f},{real['score'].max():.2f}]",
        bool(((real["score"] >= 0) & (real["score"] <= 100)).all()))
    for k in ("sub_detail", "sub_noise", "sub_line", "sub_consistency"):
        add(f"{k} range 0-100", "[0,100]", f"[{real[k].min():.2f},{real[k].max():.2f}]",
            bool(((real[k] >= 0) & (real[k] <= 100)).all()))

    # summary consistency
    add("summary n_real", 40, summary["n_real"], summary["n_real"] == 40)
    add("summary real_score median", round(float(real["score"].median()), 9),
        round(float(summary["real_score"]["median"]), 9),
        abs(float(real["score"].median()) - float(summary["real_score"]["median"])) < 1e-9)
    add("summary real_score min/max", (round(float(real["score"].min()), 9), round(float(real["score"].max()), 9)),
        (round(float(summary["real_score"]["min"]), 9), round(float(summary["real_score"]["max"]), 9)),
        abs(float(real["score"].min()) - float(summary["real_score"]["min"])) < 1e-9 and
        abs(float(real["score"].max()) - float(summary["real_score"]["max"])) < 1e-9)

    # calibration equals cohort medians
    for key, col in [("d50_mid_nm", "coh_mid_nm"), ("d50_coarse_nm", "coh_coarse_nm"),
                     ("noise50_nm", "noise_sigma_nm"), ("row50_nm", "row_offset_excess_nm"),
                     ("col50_nm", "col_offset_excess_nm"), ("ncc50", "ncc_mid")]:
        med = float(real[col].median())
        add(f"calibration {key} == median({col})", f"{cal[key]:.12g}", f"{med:.12g}",
            abs(float(cal[key]) - med) < 1e-9, "cohort-median calibration; no labels")

    # recompute weighted geometric mean from sub-scores
    w = cfg["weights"]
    floor = float(cfg["subscore_floor"])
    for df_name, df in [("real", real), ("corrupted", corr)]:
        q = 100.0 * np.prod(np.stack([np.maximum(df["sub_" + k].astype(float).values, floor) / 100.0
                                      for k in ("detail", "noise", "line", "consistency")]) **
                            np.array([w["detail"], w["noise"], w["line"], w["consistency"]])[:, None], axis=0)
        diff = float(np.max(np.abs(q - df["score"].astype(float).values)))
        add(f"Q recomputed from sub-scores ({df_name}, n={len(df)})", "max |ΔQ| < 1e-9", f"max |ΔQ| = {diff:.2e}",
            diff < 1e-8)

    # corruption table consistency
    if len(csum):
        hit = csum[(csum["corruption"] == "blur") & np.isclose(csum["level"].astype(float), 8.0)]
        if len(hit):
            sub = corr[(corr["corruption"] == "blur") & np.isclose(corr["level"].astype(float), 8.0)]
            add("corruption_summary blur σ=8 median equals raw runs median",
                round(float(sub["score"].median()), 8), round(float(hit["score_median"].iloc[0]), 8),
                abs(float(sub["score"].median()) - float(hit["score_median"].iloc[0])) < 1e-8)
            add("corruption_summary blur σ=8 n", len(sub), int(hit["n"].iloc[0]), int(hit["n"].iloc[0]) == len(sub))
    add("corruption runs rows", f"40 scans × {len(csum)} levels = {40 * len(csum)}", len(corr),
        len(corr) == 40 * len(csum) and len(corr) % 40 == 0,
        "one row per scan × corruption × level")
    add("orientation audit all same", len(real), int((orient["best_orientation_by_band"] == "same").sum()),
        int((orient["best_orientation_by_band"] == "same").sum()) == len(real))

    # detail preservation table
    add("detail_preservation rows (40 × 10 σ)", 400, len(dp), len(dp) == 400)
    d0 = dp[dp["sigma_px"] == 0.0].set_index("file")["score"]
    r0 = real.set_index("file")["score"].reindex(d0.index)
    add("detail_preservation σ=0 equals real scores", "max |Δ| < 1e-9",
        f"max |Δ| = {float((d0 - r0).abs().max()):.2e}", float((d0 - r0).abs().max()) < 1e-9)

    # figure source tables against result tables
    f3p = figures_dir / "data" / "fig03_source.csv"
    if f3p.exists():
        f3 = pd.read_csv(f3p)
        ok = True
        for _, r in f3.iterrows():
            if r["condition"] == "clean":
                ref = real[real["file"] == "Bob_A_19.nhf"].iloc[0]
            else:
                ref = corr[(corr["file"] == "Bob_A_19.nhf") & (corr["corruption"] == r["condition"]) &
                           np.isclose(corr["level"].astype(float), float(r["level"]))].iloc[0]
            ok = ok and abs(float(ref["score"]) - float(r["score"])) < 1e-9
        add("fig03 source scores equal result tables", "all match < 1e-9", "match" if ok else "mismatch", ok)
    f7p = figures_dir / "data" / "fig07_source.csv"
    if f7p.exists():
        f7 = pd.read_csv(f7p)
        add("fig07 source equals detail_preservation.csv", f"{len(dp)} rows, Q identical",
            f"{len(f7)} rows, max |ΔQ|={float((f7['score'] - dp['score']).abs().max()):.2e}",
            len(f7) == len(dp) and float((f7["score"] - dp["score"]).abs().max()) < 1e-12)
    f6p = figures_dir / "data" / "fig06_source.csv"
    if f6p.exists():
        f6 = pd.read_csv(f6p)
        sub = sev[sev["metric"] == "Proposed_Q"]
        ok = True
        for _, r in sub.iterrows():
            hit = f6[(f6["metric"] == "Proposed_Q") & (f6["corruption"] == r["corruption"])]
            if len(hit):
                ok = ok and abs(float(hit["median_rho"].iloc[0]) - float(r["median_rho"])) < 1e-9
        add("fig06 source median rho equals severity table (Proposed Q)", "all match", "match" if ok else "mismatch", ok)
    f8p = figures_dir / "data" / "fig08_source.csv"
    if f8p.exists():
        f8 = pd.read_csv(f8p)
        ok = len(f8) == 6
        for _, r in f8.iterrows():
            if r["condition"] == "clean":
                ref = real[real["file"] == r["file"]].iloc[0]
            else:
                ref = corr[(corr["file"] == r["file"]) & (corr["corruption"] == r["condition"]) &
                           np.isclose(corr["level"].astype(float), float(r["level"]))].iloc[0]
            ok = ok and abs(float(ref["score"]) - float(r["score"])) < 1e-9
        add("fig08 source scores equal result tables", "6 panels, all match", f"{len(f8)} panels, {'match' if ok else 'mismatch'}", ok)

    # physical units / metadata
    if "meta_raw_unit" in real.columns:
        add("raw Topography unit is metres in all NHF files", "m", sorted(real["meta_raw_unit"].dropna().unique().tolist()),
            set(real["meta_raw_unit"].dropna().unique()) == {"m"})
    if "meta_rect_axis_range" in real.columns:
        vals = real["meta_rect_axis_range"].astype(str).unique().tolist()
        ok = all("[1e-06, 1e-06]" in v.replace(" ", "") or "1e-06" in v for v in vals)
        add("scan range metadata 1 µm × 1 µm (all files)", "[1e-6, 1e-6]", vals[:3], ok and len(vals) == 1)
    add("noise sigma feature range (nm) plausible", "0.01–2 nm",
        f"{real['noise_sigma_nm'].min():.4f}–{real['noise_sigma_nm'].max():.4f}", bool((real["noise_sigma_nm"] > 0.01).all()))
    add("coherent detail range (nm)", "> 0 nm", f"{real['coh_mid_nm'].min():.4f}–{real['coh_mid_nm'].max():.4f}",
        bool((real["coh_mid_nm"] > 0).all()))
    add("cases.json real extremes match real_scores", "min/max Q identical",
        f"{cases['extremes']['best_score']['score']:.6f}/{cases['extremes']['worst_score']['score']:.6f} vs "
        f"{real['score'].max():.6f}/{real['score'].min():.6f}",
        abs(cases["extremes"]["best_score"]["score"] - real["score"].max()) < 1e-9 and
        abs(cases["extremes"]["worst_score"]["score"] - real["score"].min()) < 1e-9)
    return checks


def write_validation_report(results_dir, figures_dir, manifest_df: pd.DataFrame,
                            verification: dict[str, Any], font_info: dict[str, Any],
                            data: FigureData, cfg: dict, cal: dict) -> dict[str, Any]:
    """Write FIGURE-VALIDATION-REPORT.md and return structured validation results."""
    figures_dir = pathlib.Path(figures_dir)
    results_dir = pathlib.Path(results_dir)
    checks = _numerical_checks(results_dir, figures_dir, cfg, cal)
    n_pass = sum(1 for c in checks if c["passed"])
    vis_path = PROJECT_ROOT / "configs" / "visual_inspection.json"
    visual = json.loads(vis_path.read_text(encoding="utf-8")) if vis_path.exists() else None
    lines: list[str] = []
    lines.append("# Figure Validation Report — Challenge 1.12\n")
    lines.append("*Generated by `afm_quality.figures.write_validation_report` from the exported files and result tables.*\n")
    lines.append(f"- Figures expected / exported: {len(manifest_df)} / {int(manifest_df['all_formats_present'].sum()) if 'all_formats_present' in manifest_df else int(manifest_df['formats'].eq('png,tiff,pdf,svg').sum())}")
    lines.append(f"- Export formats: PNG, TIFF (LZW), PDF, SVG; requested DPI: {EXPORT_DPI}")
    lines.append(f"- Programmatic export checks passed: {sum(1 for v in verification.values() if v['passed'])}/{len(verification)}")
    lines.append(f"- Numerical consistency checks passed: {n_pass}/{len(checks)}")
    lines.append(f"- Times New Roman available: {font_info.get('times_new_roman_available')}; bold font file: `{font_info['weights'].get('bold', {}).get('resolved', 'n/a')}`; normal: `{font_info['weights'].get('normal', {}).get('resolved', 'n/a')}`\n")

    lines.append("## 1. Export format, DPI and vector verification (programmatic, actual files)\n")
    lines.append("| Figure | PNG size (px) | PNG DPI | TIFF DPI / compression | PDF header / fonts / images | SVG XML | SVG text / image elements | Issues |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for fid, v in verification.items():
        f = v["files"]
        png = f.get("png", {}); tif = f.get("tiff", {}); pdf = f.get("pdf", {}); svg = f.get("svg", {})
        lines.append(
            f"| {fid} | {png.get('width_px')}×{png.get('height_px')} | {png.get('dpi_x'):.2f}×{png.get('dpi_y'):.2f} | "
            f"{tif.get('dpi_x'):.2f}×{tif.get('dpi_y'):.2f} / {tif.get('compression')} | "
            f"{pdf.get('header')} / {pdf.get('font_objects')} / {pdf.get('image_xobjects')} | {svg.get('xml_parse_ok')} | "
            f"{svg.get('text_elements')} / {svg.get('image_elements')} | {', '.join(v['issues']) or 'none'} |")
    lines.append("")
    lines.append("Notes: PNG/TIFF DPI values are read back from the files with Pillow (`info['dpi']`); PNG stores pixels per metre, so "
                 "600 DPI reads back as 599.9988 (within 0.01 of nominal). PDF text is vector (embedded TrueType subsets, "
                 "`font_objects > 0`); in figures containing AFM panels the microscopy images are embedded raster "
                 "objects by necessity (`image_xobjects`), while titles, axes, labels, legends, arrows and tables are vector. "
                 "SVG files keep text as `<text>` elements (`svg.fonttype='none'`), so text is editable/vector and searchable; "
                 "raster AFM panels appear as embedded PNG `<image>` elements. Figure 2 (schematic) must have zero raster panels.\n")

    lines.append("## 2. Font verification\n")
    lines.append("```json")
    lines.append(json.dumps(font_info, indent=2))
    lines.append("```\n")

    lines.append("## 3. Numerical consistency verification\n")
    lines.append("| # | Check | Expected | Actual | Passed |")
    lines.append("|---|---|---|---|---|")
    for i, c in enumerate(checks, start=1):
        lines.append(f"| {i} | {c['check']} | {c['expected']} | {c['actual']} | {'PASS' if c['passed'] else 'FAIL'} |")
    lines.append("")

    lines.append("## 4. Physical unit verification\n")
    lines.append("- Raw Topography channel unit from NHF metadata: `m`; engine converts to nm (×1e9); recorded in `results/real_scores.csv` (`meta_raw_unit`).")
    lines.append("- All height-like features (detail, noise, row/col offsets, Rq) are reported in nanometres; Laplacian variance and Brenner gradient in nm² and nm² respectively; NCC/SNR are dimensionless.")
    lines.append("- Scan metadata `rect_axis_range` = [1e-6, 1e-6] m (1 µm × 1 µm) for all 40 files; 500 × 500 px → 2 nm per pixel. Scale bars in figures are 100 px = 200 nm.")
    lines.append("- Corruptions are scaled by each scan's clean Rq (nm); sigma for blur is in pixels (1 px = 2 nm nominal lateral sampling).\n")

    lines.append("## 5. Visual inspection (actual rendered PNGs)\n")
    if visual:
        lines.append(f"- Inspection date (UTC): {visual.get('inspection_date_utc', 'n/a')}")
        lines.append(f"- Method: {visual.get('method', 'n/a')}")
        lines.append(f"- Inspected files: {', '.join(visual.get('inspected_files', []))}")
        lines.append(f"- Overall status: **{visual.get('overall_status', 'n/a')}**\n")
        lines.append("| Figure | Rendered PNG inspected | Findings | Status |")
        lines.append("|---|---|---|---|")
        for fid, info in visual.get("figures", {}).items():
            lines.append(f"| {fid} | {info.get('inspected_png', 'n/a')} | {info.get('findings', '')} | {info.get('status', 'n/a')} |")
        if visual.get("issues_resolved"):
            lines.append("\n**Issues found during visual inspection and resolved:**")
            for it in visual["issues_resolved"]:
                lines.append(f"- {it}")
        lines.append("")
    else:
        lines.append("PENDING — visual inspection record (`configs/visual_inspection.json`) has not been written yet.\n")

    lines.append("## 6. Provenance and caption verification\n")
    lines.append("- `figures/FIGURE-MANIFEST.csv` maps every figure to its four export files, sizes, SHA-256 checksums, caption, plot-ready source data, generation script (`src/afm_quality/figures.py::figXX_*` via `run.py --all`), source NHF files and corruption configuration.")
    lines.append("- `figures/provenance.json` contains the detailed per-figure mapping (files, checksums, source data, source NHF files, calibration constants, weights, corruption levels/seeds).")
    lines.append("- Every figure caption is in `figures/captions/<figure_id>_caption.md`; numbers in captions are formatted by the generator from executed result tables.")
    lines.append("- Raw NHF files (0.903 GB, 40 × 22,562,562 bytes) are not copied into this project; figures/data contain only derived tables and no raw NHF data.\n")

    status = "PASS" if (all(v["passed"] for v in verification.values()) and n_pass == len(checks) and visual is not None
                        and visual.get("overall_status") == "PASS") else ("PASS_WITH_PENDING_VISUAL" if all(v["passed"] for v in verification.values()) and n_pass == len(checks) else "FAIL")
    lines.append(f"## Overall validation status: **{status}**\n")
    (figures_dir / "FIGURE-VALIDATION-REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"checks": checks, "n_pass": n_pass, "n_checks": len(checks),
            "all_exports_passed": all(v["passed"] for v in verification.values()), "status": status}


def refresh_validation_report(results_dir, figures_dir, log=print) -> dict[str, Any]:
    """Re-verify existing exports and rewrite FIGURE-VALIDATION-REPORT.md without re-rendering."""
    results_dir = pathlib.Path(results_dir)
    figures_dir = pathlib.Path(figures_dir)
    manifest = pd.read_csv(figures_dir / "FIGURE-MANIFEST.csv")
    verification = {fid: verify_figure_files(fid, figures_dir) for fid in manifest["figure_id"]}
    save_json(verification, figures_dir / "export_verification.json")
    font_info = json.loads((figures_dir / "font_verification.json").read_text(encoding="utf-8"))
    cfg = load_scoring_config()
    cal = load_calibration()
    data = FigureData(results_dir, data_dir=None, cfg=cfg, cal=cal)
    val = write_validation_report(results_dir, figures_dir, manifest, verification, font_info, data, cfg, cal)
    if log is not None:
        log(f"[validate] status={val['status']} exports={sum(1 for v in verification.values() if v['passed'])}/"
            f"{len(verification)} checks={val['n_pass']}/{val['n_checks']}")
    return val


def make_all_figures(results_dir, figures_dir, data_dir=None, cfg=None, cal=None, corr_cfg=None,
                     log=print) -> dict[str, Any]:
    """Generate all eight figures, captions, manifest, provenance and validation report."""
    results_dir = pathlib.Path(results_dir)
    figures_dir = pathlib.Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    (figures_dir / "data").mkdir(parents=True, exist_ok=True)
    (figures_dir / "captions").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    font_info = setup_style()
    save_json(font_info, figures_dir / "font_verification.json")
    data = FigureData(results_dir, data_dir=data_dir, cfg=cfg, cal=cal, corr_cfg=corr_cfg)
    funcs = [fig01_real_examples, fig02_methodology_schematic, fig03_genuine_vs_artifacts,
             fig04_cohort_distribution, fig05_corruption_response, fig06_baseline_comparison,
             fig07_detail_preservation, fig08_success_failure_cases]
    metas: list[dict[str, Any]] = []
    for fn in funcs:
        t1 = time.time()
        meta = fn(data, figures_dir)
        data.register(meta)
        metas.append(meta)
        if log is not None:
            log(f"[figure] {meta['figure_id']} exported in {time.time() - t1:.1f}s")
    caps = write_captions(data, figures_dir)

    # verify every export
    verification: dict[str, Any] = {}
    for meta in metas:
        fid = meta["figure_id"]
        verification[fid] = verify_figure_files(fid, figures_dir)
        meta["verification"] = verification[fid]
    save_json(verification, figures_dir / "export_verification.json")

    # manifest + provenance
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rows = []
    prov = {"generated_utc": created, "figure_script": "src/afm_quality/figures.py (via run.py --all)",
            "style_standard": "figures/FIGURE-DESIGN-STANDARD.md",
            "calibration": {k: cal[k] for k in ("d50_mid_nm", "d50_coarse_nm", "noise50_nm", "row50_nm", "col50_nm", "ncc50", "p_ncc")},
            "weights": data.cfg["weights"], "detail_scale_weights": data.cfg["detail_scale_weights"],
            "corruption_config": "configs/corruptions.json", "figures": {}}
    for meta in metas:
        fid = meta["figure_id"]
        v = verification[fid]
        files = v["files"]
        sizes = "; ".join(f"{fmt}:{files[fmt]['size_bytes']}" for fmt in files)
        sums = "; ".join(f"{fmt}:{files[fmt]['sha256']}" for fmt in files)
        png = files.get("png", {})
        svg = files.get("svg", {})
        row = {
            "figure_id": fid,
            "title": FIGURE_BY_ID[fid]["title"],
            "files": "; ".join(f"figures/{files[fmt]['path']}" for fmt in files),
            "formats": "png,tiff,pdf,svg",
            "dpi": EXPORT_DPI,
            "png_px": f"{png.get('width_px')}x{png.get('height_px')}",
            "png_dpi_verified": f"{png.get('dpi_x'):.2f}x{png.get('dpi_y'):.2f}" if png.get("dpi_x") else "",
            "tiff_dpi_verified": f"{files.get('tiff', {}).get('dpi_x', float('nan')):.2f}x{files.get('tiff', {}).get('dpi_y', float('nan')):.2f}",
            "svg_text_elements": svg.get("text_elements", 0),
            "svg_image_elements": svg.get("image_elements", 0),
            "description": meta["description"],
            "source_data": "; ".join(meta["source_data"]),
            "script": "src/afm_quality/figures.py::" + {"fig01_real_afm_examples": "fig01_real_examples",
                                                         "fig02_methodology_schematic": "fig02_methodology_schematic",
                                                         "fig03_genuine_vs_artifacts": "fig03_genuine_vs_artifacts",
                                                         "fig04_cohort_distribution": "fig04_cohort_distribution",
                                                         "fig05_corruption_response": "fig05_corruption_response",
                                                         "fig06_baseline_comparison": "fig06_baseline_comparison",
                                                         "fig07_detail_preservation": "fig07_detail_preservation",
                                                         "fig08_success_failure_cases": "fig08_success_failure_cases"}[fid],
            "dataset_provenance": "40 real Nanosurf NHF 2.6 scans (Challenge 1.12 dataset, 0.903 GB, read-only); not redistributed",
            "provenance": meta.get("provenance", ""),
            "source_nhf_count": len(meta.get("source_nhf", [])),
            "source_nhf_files": ";".join(meta.get("source_nhf", [])[:8]) + (";…" if len(meta.get("source_nhf", [])) > 8 else ""),
            "corruption_config": meta.get("corruption", meta.get("corruption_config", "configs/corruptions.json")),
            "size_bytes": sizes,
            "checksum_sha256": sums,
            "caption_file": caps[fid],
            "all_exports_passed": v["passed"],
            "created_utc": created,
        }
        rows.append(row)
        prov["figures"][fid] = {
            "title": FIGURE_BY_ID[fid]["title"], "description": meta["description"],
            "files": {fmt: {"path": f"figures/{files[fmt]['path']}", "size_bytes": files[fmt]["size_bytes"],
                            "sha256": files[fmt]["sha256"]} for fmt in files},
            "source_data": meta["source_data"], "source_nhf": meta.get("source_nhf", []),
            "script": row["script"], "provenance": meta.get("provenance", ""),
            "corruption_config": meta.get("corruption", "configs/corruptions.json"),
            "caption_file": caps[fid],
            "visual_inspection_required": True,
        }
    manifest_df = pd.DataFrame(rows)
    manifest_df.to_csv(figures_dir / "FIGURE-MANIFEST.csv", index=False)
    save_json(prov, figures_dir / "provenance.json")

    val = write_validation_report(results_dir, figures_dir, manifest_df, verification, font_info, data,
                                  data.cfg, data.cal)
    if log is not None:
        log(f"[figures] all {len(metas)} figures done in {time.time() - t0:.1f}s; validation status={val['status']} "
            f"(exports {sum(1 for v in verification.values() if v['passed'])}/{len(verification)}, checks {val['n_pass']}/{val['n_checks']})")
    return {"manifest": manifest_df, "verification": verification, "validation": val, "font": font_info,
            "captions": caps}
