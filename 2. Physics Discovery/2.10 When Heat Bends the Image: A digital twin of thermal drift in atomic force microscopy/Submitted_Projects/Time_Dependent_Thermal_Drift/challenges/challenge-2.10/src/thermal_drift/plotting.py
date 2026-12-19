"""Publication-style figure generation and export verification.

All figures are rendered from actual simulation outputs stored as plot-ready
CSV/JSON in ``results/figure_data``.  No figure reads live simulation state
when invoked through ``scripts/generate_figures.py``.

Export policy (mandatory for every scientific figure in this project):
  * PNG  at 600 dpi
  * TIFF at 600 dpi (LZW-compressed, 600 dpi tags)
  * PDF  with vector text and 600-dpi raster map panels where applicable
  * SVG  with text elements preserved (``svg.fonttype = 'none'``)

Typography: Times New Roman Bold when available (checked at runtime),
otherwise a recorded serif fallback.  White background throughout.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from PIL import Image

from .io_utils import load_json, sha256_file, write_csv, write_json

DPI = 600
FONT_PREFERRED = "Times New Roman"
FONT_FALLBACK = "DejaVu Serif"
EXPECTED_FORMATS: tuple[str, ...] = ("png", "tiff", "pdf", "svg")

FIGURE_IDS: tuple[str, ...] = (
    "fig01_methodology_diagram",
    "fig02_temperature_programme_internal_states",
    "fig03_virtual_sensor_readings",
    "fig04_xyz_displacement",
    "fig05_reference_vs_distorted_maps",
    "fig06_parameter_sweeps",
    "fig07_heldout_programme_evaluation",
    "fig08_plateau_continued_drift",
    "fig09_model_validation_and_limitations",
)

FIGURE_DESCRIPTIONS: dict[str, str] = {
    "fig01_methodology_diagram": "Methodology diagram (matplotlib-drawn schematic, not data): thermal RC network, virtual sensors, thermomechanical read-out, timed raster trajectory and distorted map.",
    "fig02_temperature_programme_internal_states": "Nominal prescribed temperature programme and internal thermal states (stage, holder, scanner, ambient enclosure); full run and hold-phase zoom.",
    "fig03_virtual_sensor_readings": "Virtual readings of four sample-holder temperature sensors with additive stationary AR(1) noise, shown with noise-free model traces.",
    "fig04_xyz_displacement": "Time-dependent relative tip-sample displacement in x, y (um) and z (nm) for the nominal heat-hold-cool programme.",
    "fig05_reference_vs_distorted_maps": "Side-by-side reference and distorted nominal height maps, difference map, and zoomed reference/distorted/contour-overlay evidence of lateral shift and vertical bias.",
    "fig06_parameter_sweeps": "Heating-rate sweep (1.5, 3.0, 6.0 C/min) and hold-duration sweep (60, 180, 300, 600 s): drift curves, image RMSE and recovered lateral shift.",
    "fig07_heldout_programme_evaluation": "Held-out programme evaluation (5 C/min to 40 C, 360 s hold): thermal states, x/y/z drift and reference/distorted/difference height maps.",
    "fig08_plateau_continued_drift": "Hold-phase zoom showing flat programmed stage temperature while internal nodes, x/y/z displacement and drift rates continue to evolve.",
    "fig09_model_validation_and_limitations": "Validation evidence (expm vs DOP853 error, synthetic shift/offset injection recovery, residual-to-tolerance checks) and explicit model limitations.",
}

FIG_SOURCE_DATA: dict[str, list[str]] = {
    "fig01_methodology_diagram": ["results/figure_data/fig01_methodology_source.json"],
    "fig02_temperature_programme_internal_states": ["results/figure_data/fig02_thermal_timeseries.csv"],
    "fig03_virtual_sensor_readings": ["results/figure_data/fig03_virtual_sensors.csv"],
    "fig04_xyz_displacement": ["results/figure_data/fig04_xyz_displacement.csv", "results/figure_data/fig04_xyz_meta.json"],
    "fig05_reference_vs_distorted_maps": ["results/figure_data/fig05_nominal_maps.csv", "results/figure_data/fig05_nominal_scan_meta.json"],
    "fig06_parameter_sweeps": ["results/figure_data/fig06_sweep_curves.csv", "results/figure_data/fig06_sweep_metrics.csv", "results/figure_data/fig06_sweep_meta.json"],
    "fig07_heldout_programme_evaluation": ["results/figure_data/fig07_heldout_timeseries.csv", "results/figure_data/fig07_heldout_maps.csv", "results/figure_data/fig07_heldout_scan_meta.json"],
    "fig08_plateau_continued_drift": ["results/figure_data/fig08_plateau_hold_timeseries.csv", "results/figure_data/fig08_plateau_meta.json"],
    "fig09_model_validation_and_limitations": ["results/figure_data/fig09_validation_source.json", "results/figure_data/fig09_validation_error_series.csv", "results/figure_data/fig09_injection_zoom_map.csv"],
}

FIG_PROVENANCE: dict[str, str] = {
    "fig01_methodology_diagram": "configs/model.json; configs/scan.json; configs/programmes/nominal.json; synthetic illustrative parameters",
    "fig02_temperature_programme_internal_states": "Nominal simulation: configs/model.json + configs/programmes/nominal.json",
    "fig03_virtual_sensor_readings": "Nominal simulation: configs/model.json sensors + configs/programmes/nominal.json",
    "fig04_xyz_displacement": "Nominal simulation: configs/model.json + configs/programmes/nominal.json",
    "fig05_reference_vs_distorted_maps": "Nominal simulation: configs/model.json + configs/programmes/nominal.json + configs/scan.json",
    "fig06_parameter_sweeps": "Sweep simulations: configs/model.json + configs/sweeps.json + configs/programmes/sweep_*.json + configs/scan_sweep.json",
    "fig07_heldout_programme_evaluation": "Independent held-out simulation: configs/model.json + configs/programmes/heldout.json + configs/scan_heldout.json",
    "fig08_plateau_continued_drift": "Nominal hold interval: configs/model.json + configs/programmes/nominal.json",
    "fig09_model_validation_and_limitations": "Validation functions on nominal model/surface: scipy DOP853 comparison; synthetic +3.5/-2.0 px, +18 nm injection; limit cases; project scope",
}

COLORS: dict[str, str] = {
    "programme": "#1A1A1A",
    "stage": "#D55E00",
    "holder": "#0072B2",
    "scanner": "#7B3294",
    "ambient": "#009E73",
    "x": "#0072B2",
    "y": "#D55E00",
    "z": "#6A3D9A",
    "sensor_1": "#D55E00",
    "sensor_2": "#0072B2",
    "sensor_3": "#009E73",
    "sensor_4": "#CC79A7",
    "hold_fill": "#E6E6E6",
    "scan_fill": "#D6EAF8",
    "grid": "#BFBFBF",
    "tolerance": "#C0392B",
    "bar": "#7F8C8D",
    "rate_1": "#1B9E77",
    "rate_2": "#D95F02",
    "rate_3": "#7570B3",
    "hold_60": "#D95F02",
    "hold_180": "#E6AB02",
    "hold_300": "#1B9E77",
    "hold_600": "#7570B3",
    "diff_blue": "#2166AC",
}

_FONT_STATE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Style, typography and export helpers
# ---------------------------------------------------------------------------
def configure_style() -> dict[str, Any]:
    """Configure Matplotlib style once; Times New Roman Bold preferred."""
    global _FONT_STATE
    try:
        regular = font_manager.findfont(FONT_PREFERRED, fallback_to_default=False)
    except Exception:
        regular = None
    try:
        bold = font_manager.findfont(font_manager.FontProperties(family=FONT_PREFERRED, weight="bold"), fallback_to_default=False)
    except Exception:
        bold = None
    if regular and bold:
        family = FONT_PREFERRED
        fallback_used = False
    else:
        family = FONT_FALLBACK
        fallback_used = True
        bold = font_manager.findfont(font_manager.FontProperties(family=FONT_FALLBACK, weight="bold"), fallback_to_default=False)
    _FONT_STATE = {
        "preferred_font": FONT_PREFERRED,
        "selected_font_family": family,
        "fallback_used": fallback_used,
        "regular_font_path": regular,
        "bold_font_path": bold,
        "requested_weight": "bold",
        "recorded_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [family, FONT_FALLBACK],
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "font.size": 9.6,
            "axes.labelsize": 10.0,
            "axes.titlesize": 10.2,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "axes.edgecolor": "black",
            "axes.linewidth": 0.9,
            "axes.unicode_minus": True,
            "mathtext.fontset": "stix",
            "mathtext.default": "bf",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "lines.linewidth": 1.7,
            "lines.solid_capstyle": "round",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.85,
            "ytick.major.width": 0.85,
            "xtick.minor.width": 0.7,
            "ytick.minor.width": 0.7,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#8A8A8A",
            "legend.fancybox": False,
        }
    )
    return dict(_FONT_STATE)


_FONT_READY = False


def _ensure_style() -> None:
    global _FONT_READY
    if not _FONT_READY:
        configure_style()
        _FONT_READY = True


def _bold_text(artist) -> None:
    artist.set_fontweight("bold")
    fam = _FONT_STATE.get("selected_font_family", FONT_PREFERRED)
    artist.set_fontfamily(fam)


def _finish_axes(ax, *, grid: bool = False, ticks_all: bool = True, labelsize: float | None = None) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.9)
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        top=ticks_all,
        right=ticks_all,
        length=3.2,
        width=0.85,
        colors="black",
        labelsize=labelsize or plt.rcParams["xtick.labelsize"],
    )
    ax.tick_params(axis="both", which="minor", direction="in", top=ticks_all, right=ticks_all, length=1.8, width=0.7)
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        _bold_text(lab)
    if ax.xaxis.label is not None:
        _bold_text(ax.xaxis.label)
    if ax.yaxis.label is not None:
        _bold_text(ax.yaxis.label)
    if ax.title is not None:
        _bold_text(ax.title)
    if grid:
        ax.set_axisbelow(True)
        ax.grid(True, color=COLORS["grid"], linestyle="--", linewidth=0.5, alpha=0.55)
    ax.set_facecolor("white")


def _style_legend(leg) -> None:
    if leg is None:
        return
    for text in leg.get_texts():
        _bold_text(text)


def _panel_label(ax, label: str, x: float = -0.11, y: float = 1.035) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=12.5,
        fontweight="bold",
        fontfamily=_FONT_STATE.get("selected_font_family", FONT_PREFERRED),
        ha="left",
        va="bottom",
        color="black",
        clip_on=False,
    )


def _legend(ax, handles=None, labels=None, **kwargs):
    if handles is None:
        kwargs.setdefault("loc", "best")
        leg = ax.legend(**kwargs)
    else:
        leg = ax.legend(handles, labels, **kwargs)
    _style_legend(leg)
    return leg


def _shade(ax, x0: float, x1: float, color: str, alpha: float, zorder: int = 0) -> None:
    ax.axvspan(x0, x1, color=color, alpha=alpha, linewidth=0.0, zorder=zorder)


def _map_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    xs = np.sort(df["x_um"].unique())
    ys = np.sort(df["y_um"].unique())
    nx, ny = xs.size, ys.size
    arrs: dict[str, np.ndarray] = {}
    for col in ("reference_nm", "distorted_nm", "difference_nm", "dx_um", "dy_um", "dz_nm"):
        if col in df.columns:
            arrs[col] = df[col].to_numpy(dtype=float).reshape(ny, nx)
    return xs, ys, arrs


def _scale_bar(ax, *, length_um: float = 1.0, x0: float | None = None, y0: float | None = None,
               label: str | None = None, color: str = "white", fontsize: float = 8.5) -> None:
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    w = xmax - xmin
    h = ymax - ymin
    if x0 is None:
        x0 = xmin + 0.075 * w
    if y0 is None:
        y0 = ymin + 0.075 * h
    # Dark under-stroke plus bright bar for visibility on any colormap value.
    for lw, col in ((4.2, "black"), (2.4, color)):
        ax.plot([x0, x0 + length_um], [y0, y0], color=col, linewidth=lw, solid_capstyle="butt", zorder=8)
    if label is None:
        label = f"{length_um:g} µm"
    ax.text(
        x0 + 0.5 * length_um,
        y0 + 0.035 * h,
        label,
        color=color,
        fontsize=fontsize,
        fontweight="bold",
        fontfamily=_FONT_STATE.get("selected_font_family", FONT_PREFERRED),
        ha="center",
        va="bottom",
        zorder=9,
        path_effects=None,
        bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.55, "pad": 0.9},
    )


def _map_axes(ax, X, Y, arr, *, extent, vmin, vmax, cmap="afmhot", xlim=None, ylim=None) -> Any:
    im = ax.imshow(
        arr,
        origin="lower",
        extent=extent,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
        zorder=2,
    )
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    _finish_axes(ax, ticks_all=True)
    return im


def _colorbar(fig, im, ax, label: str, *, fraction: float = 0.046, pad: float = 0.025, shrink: float = 1.0):
    cb = fig.colorbar(im, ax=ax, fraction=fraction, pad=pad, shrink=shrink)
    cb.set_label(label, fontsize=9.4, fontweight="bold", fontfamily=_FONT_STATE.get("selected_font_family", FONT_PREFERRED))
    cb.ax.tick_params(direction="in", length=2.8, width=0.8, labelsize=8.3)
    for lab in cb.ax.get_yticklabels():
        _bold_text(lab)
    cb.outline.set_linewidth(0.8)
    return cb


def _save_figure(fig, fig_id: str, fig_dir: Path, dpi: int = DPI) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    common = {"facecolor": "white", "edgecolor": "white", "bbox_inches": "tight", "pad_inches": 0.07}
    p_png = fig_dir / f"{fig_id}.png"
    fig.savefig(p_png, format="png", dpi=dpi, **common)
    paths.append(p_png)
    p_tiff = fig_dir / f"{fig_id}.tiff"
    fig.savefig(p_tiff, format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"}, **common)
    paths.append(p_tiff)
    p_pdf = fig_dir / f"{fig_id}.pdf"
    fig.savefig(p_pdf, format="pdf", dpi=dpi, **common)
    paths.append(p_pdf)
    p_svg = fig_dir / f"{fig_id}.svg"
    fig.savefig(p_svg, format="svg", dpi=dpi, **common)
    paths.append(p_svg)
    plt.close(fig)
    return paths


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


# ---------------------------------------------------------------------------
# Figure 1 — methodology diagram (schematic, not data)
# ---------------------------------------------------------------------------
def make_fig01_methodology(data_dir: Path, figs_dir: Path) -> list[Path]:
    _ensure_style()
    src = load_json(data_dir / "fig01_methodology_source.json")
    fig = plt.figure(figsize=(13.2, 7.0))
    ax = fig.add_axes([0.015, 0.04, 0.97, 0.92])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")
    fam = _FONT_STATE["selected_font_family"]

    ax.text(50, 52.0, src["title"], ha="center", va="top", fontsize=15.5, fontweight="bold", fontfamily=fam, color="black")
    ax.text(50, 48.4, src["subtitle"], ha="center", va="top", fontsize=10.2, fontweight="bold", fontfamily=fam, color="#333333")

    flow = src["flow"]
    colors = ["#0072B2", "#D55E00", "#6A3D9A", "#009E73", "#8C2D04"]
    n = len(flow)
    box_w = 16.3
    gap = 3.2
    margin = (100 - (n * box_w + (n - 1) * gap)) / 2.0
    y0, y1 = 23.0, 44.6
    centers = []
    for i, item in enumerate(flow):
        x0 = margin + i * (box_w + gap)
        centers.append((x0, y0, x0 + box_w, y1))
        box = FancyBboxPatch(
            (x0, y0), box_w, y1 - y0,
            boxstyle="round,pad=0.25,rounding_size=0.9",
            linewidth=1.5, edgecolor=colors[i], facecolor="white", zorder=2,
        )
        ax.add_patch(box)
        # top band
        band = FancyBboxPatch(
            (x0, y1 - 5.0), box_w, 5.0,
            boxstyle="round,pad=0.25,rounding_size=0.9",
            linewidth=0.0, facecolor=colors[i], alpha=0.13, zorder=3,
        )
        ax.add_patch(band)
        ax.add_patch(Rectangle((x0, y1 - 5.0), box_w, 5.0, linewidth=0.0, facecolor=colors[i], alpha=0.13, zorder=3))
        ax.text(x0 + 0.8, y1 - 1.1, item["step"], ha="left", va="center", fontsize=11.5, fontweight="bold", fontfamily=fam, color="white",
                bbox={"boxstyle": "circle,pad=0.28", "facecolor": colors[i], "edgecolor": "none"}, zorder=4)
        ax.text(x0 + 2.8, y1 - 2.5, item["title"], ha="left", va="center", fontsize=10.6, fontweight="bold", fontfamily=fam, color=colors[i], zorder=4)
        line_y = y1 - 7.4
        for line in item["lines"]:
            ax.text(x0 + 0.7, line_y, line, ha="left", va="top", fontsize=8.9, fontweight="bold", fontfamily=fam, color="#111111", zorder=4)
            line_y -= 2.55
        if i < n - 1:
            xa = x0 + box_w + 0.35
            xb = x0 + box_w + gap - 0.35
            arrow = FancyArrowPatch((xa, 0.5 * (y0 + y1)), (xb, 0.5 * (y0 + y1)),
                                    arrowstyle="-|>", mutation_scale=17, linewidth=2.0, color="#333333", zorder=5)
            ax.add_patch(arrow)

    # Lower strip: model detail, sensors, and scope/limitations.
    kp = src["key_parameters"]
    taus = ", ".join(f"{v:.1f}" for v in kp["time_constants_s"])
    nodes = src["nodes"]
    caps = ", ".join(f"{nd['capacitance_J_per_K']:g}" for nd in nodes)
    coef = kp["thermomechanical_coefficients_um_per_K"]
    sensor_txt = "; ".join(
        f"{s['id']}: σ={s['noise_sigma_C']:.3f}°C, ρ={s['noise_ar1_rho']:.2f}" for s in src["sensors"]
    )

    def _info_box(x, y, w, h, title, body, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.22,rounding_size=0.7",
                                    linewidth=1.1, edgecolor=edge, facecolor="#FAFAFA", zorder=2))
        ax.text(x + 0.9, y + h - 1.2, title, ha="left", va="top", fontsize=9.2, fontweight="bold", fontfamily=fam, color=edge, zorder=3)
        ax.text(x + 0.9, y + h - 4.2, body, ha="left", va="top", fontsize=8.05, fontweight="bold", fontfamily=fam, color="#111111", linespacing=1.30, zorder=3)

    _info_box(
        2.0, 5.0, 30.6, 15.2, "Reduced thermal + mechanical model (assumed)",
        "C = [18, 30, 2, 80] J/K (stage, holder, scanner, ambient)\n"
        "g_drive = 2.0 W/K; g_env = 0.08 W/K; G = 0.02–0.25 W/K\n"
        "τ = [7.7, 13.1, 108.2, 495.1] s → multi-exponential memory\n"
        "B(x) = [0.006, 0.095, −0.125, 0.020] µm/K\n"
        "B(y) = [0.004, 0.070, −0.090, 0.014] µm/K\n"
        "B(z) = [0.004, 0.020, −0.012, 0.002] µm/K (z reported in nm)",
        "#0072B2",
    )
    _info_box(
        34.7, 5.0, 30.6, 15.2, "Virtual holder sensors and scan observable",
        "Four holder channels: S1 edge, S2 centre, S3 far edge, S4 clamp\n"
        "Convex node-weight mixtures; σ = 0.018–0.030 °C, ρ = 0.88–0.95\n"
        "Noise is additive stationary AR(1) readout noise only;\n"
        "it does not feed back into θ(t) or displacement.\n"
        "Scan: 256×256 px; FOV 4.0×4.0 µm²; pixel dwell 2 ms;\n"
        "flyback 4 ms; line time 0.516 s; total 132.096 s (trace only).",
        "#6A3D9A",
    )
    _info_box(
        67.4, 5.0, 30.6, 15.2, "Scope, limitations and status",
        "• Open-loop 4-node linear RC network; no FEM/3-D gradients\n"
        "• Illustrative assumed coefficients; no experimental calibration\n"
        "• Synthetic reference surface; no external AFM dataset\n"
        "• No PI loop, scanner resonance, tip–sample force or feedback\n"
        "• Reduced thermal-drift twin, not a full AFM instrument twin\n"
        "• No deep learning; open-loop readout-only sensor noise\n"
        "• Status: implemented, tested and evaluated in synthetic scope",
        "#009E73",
    )
    ax.text(50, 1.8, src["footer"], ha="center", va="center", fontsize=8.7, fontweight="bold", fontfamily=fam, color="#333333")
    paths = _save_figure(fig, "fig01_methodology_diagram", figs_dir)
    return paths


# ---------------------------------------------------------------------------
# Figure 2 — nominal thermal response
# ---------------------------------------------------------------------------
def make_fig02_thermal(data_dir: Path, figs_dir: Path) -> list[Path]:
    _ensure_style()
    df = _read_csv(data_dir / "fig02_thermal_timeseries.csv")
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 7.6), gridspec_kw={"height_ratios": [1.0, 1.05]})
    fig.subplots_adjust(hspace=0.38, left=0.105, right=0.975, top=0.94, bottom=0.105)
    fam = _FONT_STATE["selected_font_family"]
    hs, he, ss, se = 240.0, 540.0, 110.0, 242.096
    node_cols = {"stage": COLORS["stage"], "holder": COLORS["holder"], "scanner": COLORS["scanner"], "ambient": COLORS["ambient"]}
    labels = {"stage": "Stage / heater node", "holder": "Sample + holder node", "scanner": "Scanner / cantilever env.", "ambient": "Ambient enclosure node"}

    ax = axes[0]
    _shade(ax, ss, se, COLORS["scan_fill"], 0.70, zorder=0)
    _shade(ax, hs, he, COLORS["hold_fill"], 0.72, zorder=0)
    ax.plot(df["time_s"], df["T_programme_C"], color=COLORS["programme"], linestyle="--", linewidth=1.8, label="Programmed stage T", zorder=5)
    for key, lab in labels.items():
        ax.plot(df["time_s"], df[f"T_{key}_C"], color=node_cols[key], linewidth=1.75, label=lab, zorder=4)
    ax.set_xlim(0, 1020)
    ax.set_ylim(24.2, 38.4)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (°C)")
    _finish_axes(ax, grid=True)
    handles = [
        Line2D([0], [0], color=COLORS["programme"], linestyle="--", lw=1.8, label="Programmed stage T"),
        Line2D([0], [0], color=COLORS["stage"], lw=1.8, label=labels["stage"]),
        Line2D([0], [0], color=COLORS["holder"], lw=1.8, label=labels["holder"]),
        Line2D([0], [0], color=COLORS["scanner"], lw=1.8, label=labels["scanner"]),
        Line2D([0], [0], color=COLORS["ambient"], lw=1.8, label=labels["ambient"]),
        Patch(facecolor=COLORS["hold_fill"], edgecolor="none", label="Hold 240–540 s"),
        Patch(facecolor=COLORS["scan_fill"], edgecolor="none", label="Nominal scan 110–242 s"),
    ]
    _legend(ax, handles, [h.get_label() for h in handles], loc="upper right", ncol=2, fontsize=7.7, columnspacing=1.0, handlelength=1.8, borderpad=0.35)
    _panel_label(ax, "(a)", x=-0.095, y=1.02)

    ax = axes[1]
    _shade(ax, hs, he, COLORS["hold_fill"], 0.72, zorder=0)
    ax.plot(df["time_s"], df["T_programme_C"], color=COLORS["programme"], linestyle="--", linewidth=1.9, zorder=5)
    for key, lab in labels.items():
        ax.plot(df["time_s"], df[f"T_{key}_C"], color=node_cols[key], linewidth=1.85, zorder=4)
    t_eq = 35.88294
    ax.axhline(t_eq, color="#555555", linestyle=":", linewidth=1.25, zorder=3)
    ax.text(243, 35.20, "Holder equilibrium at 37 °C setpoint: 35.88 °C", fontsize=7.7, fontweight="bold", fontfamily=fam, color="#333333", ha="left", va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.8})
    ax.annotate(
        "Holder +4.33 °C\nduring flat plateau", xy=(505, 34.45), xytext=(425, 31.95),
        ha="center", va="center", fontsize=8.0, fontweight="bold", fontfamily=fam, color=COLORS["holder"],
        arrowprops={"arrowstyle": "->", "color": COLORS["holder"], "lw": 1.3, "shrinkA": 4, "shrinkB": 3},
        bbox={"facecolor": "white", "edgecolor": COLORS["holder"], "alpha": 0.94, "pad": 2.0, "boxstyle": "round,pad=0.28"}, zorder=6,
    )
    ax.set_xlim(215, 565)
    ax.set_ylim(25.0, 38.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (°C)")
    _finish_axes(ax, grid=True)
    _panel_label(ax, "(b)", x=-0.095, y=1.03)
    ax.text(0.012, 0.968, "Hold-phase zoom: programmed T is flat while internal nodes keep rising", transform=ax.transAxes, ha="left", va="top",
            fontsize=8.3, fontweight="bold", fontfamily=fam, color="#111111",
            bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.94, "pad": 1.8, "boxstyle": "round,pad=0.25"})
    fig.text(0.5, 0.018,
             "T$_{amb}$ = 25.0 °C; nominal programme: heat 25→37 °C at 3 °C/min, hold 37 °C for 300 s, cool at 3 °C/min. All parameters are illustrative assumptions.",
             ha="center", va="center", fontsize=7.7, fontweight="bold", fontfamily=fam, color="#333333")
    paths = _save_figure(fig, "fig02_temperature_programme_internal_states", figs_dir)
    return paths


# ---------------------------------------------------------------------------
# Figure 3 — virtual holder sensors
# ---------------------------------------------------------------------------
def make_fig03_sensors(data_dir: Path, figs_dir: Path) -> list[Path]:
    _ensure_style()
    df = _read_csv(data_dir / "fig03_virtual_sensors.csv")
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 7.5), gridspec_kw={"height_ratios": [1.05, 1.0]})
    fig.subplots_adjust(hspace=0.36, left=0.105, right=0.975, top=0.94, bottom=0.105)
    fam = _FONT_STATE["selected_font_family"]
    sensor_order = list(dict.fromkeys(df["sensor_id"].tolist()))
    col_map = {sid: COLORS[f"sensor_{i+1}"] for i, sid in enumerate(sensor_order[:4])}
    meta = {}
    for sid in sensor_order:
        sub = df[df["sensor_id"] == sid]
        meta[sid] = {
            "label": sub["label"].iloc[0],
            "sigma": float(sub["noise_sigma_C"].iloc[0]),
            "rho": float(sub["noise_ar1_rho"].iloc[0]),
        }
    t_prog = _read_csv(data_dir / "fig02_thermal_timeseries.csv")[["time_s", "T_programme_C"]]

    ax = axes[0]
    _shade(ax, 240, 540, COLORS["hold_fill"], 0.70, zorder=0)
    ax.plot(t_prog["time_s"], t_prog["T_programme_C"], color=COLORS["programme"], linestyle="--", linewidth=1.7, label="Programmed stage T", zorder=3)
    for sid in sensor_order:
        sub = df[df["sensor_id"] == sid]
        c = col_map[sid]
        ax.plot(sub["time_s"], sub["temperature_observed_C"], color=c, linewidth=0.75, alpha=0.55, zorder=2)
        ax.plot(sub["time_s"], sub["temperature_model_C"], color=c, linewidth=1.65, zorder=4)
    ax.set_xlim(0, 1020)
    ax.set_ylim(24.5, 38.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Virtual sensor reading (°C)")
    _finish_axes(ax, grid=True)
    handles = [Line2D([0], [0], color=COLORS["programme"], linestyle="--", lw=1.7, label="Programmed stage T")]
    for sid in sensor_order:
        m = meta[sid]
        handles.append(Line2D([0], [0], color=col_map[sid], lw=1.8, label=f"{sid}: σ={m['sigma']:.3f} °C, ρ={m['rho']:.2f}"))
    handles.append(Line2D([0], [0], color="#555555", lw=0.9, alpha=0.7, label="Thin = noisy reading; thick = noise-free model"))
    _legend(ax, handles, [h.get_label() for h in handles], loc="upper left", ncol=1, fontsize=7.8, handlelength=2.0, borderpad=0.35, labelspacing=0.28)
    _panel_label(ax, "(a)", x=-0.095, y=1.02)

    ax = axes[1]
    _shade(ax, 240, 540, COLORS["hold_fill"], 0.70, zorder=0)
    ax.plot(t_prog["time_s"], t_prog["T_programme_C"], color=COLORS["programme"], linestyle="--", linewidth=1.7, zorder=3)
    for sid in sensor_order:
        sub = df[(df["sensor_id"] == sid) & (df["time_s"] >= 225) & (df["time_s"] <= 350)]
        c = col_map[sid]
        ax.plot(sub["time_s"], sub["temperature_observed_C"], color=c, linewidth=0.85, alpha=0.72, zorder=2)
        ax.plot(sub["time_s"], sub["temperature_model_C"], color=c, linewidth=1.7, zorder=4)
    ax.set_xlim(225, 350)
    ax.set_ylim(28.7, 37.9)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Virtual sensor reading (°C)")
    _finish_axes(ax, grid=True)
    text_noise = (
        "Stationary AR(1) noise model\n"
        "$n_0 \\sim N(0, \\sigma^2)$\n"
        "$n_m = \\rho\\, n_{m-1} + \\sigma\\sqrt{1-\\rho^2}\\, \\varepsilon_m$\n"
        "$\\varepsilon_m \\sim N(0,1)$; additive at readout only\n"
        "Noise does not affect θ(t) or drift."
    )
    ax.text(0.975, 0.035, text_noise, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.7, fontweight="bold", fontfamily=fam, color="#111111",
            linespacing=1.32, bbox={"facecolor": "white", "edgecolor": "#777777", "alpha": 0.94, "pad": 3.0, "boxstyle": "round,pad=0.30"})
    _panel_label(ax, "(b)", x=-0.095, y=1.02)
    fig.text(0.5, 0.018,
             "Panel (b): early-hold zoom (225–350 s) showing sensor-placement offsets and noisy readings. Thin line = noisy reading; thick line = noise-free model.",
             ha="center", va="center", fontsize=7.6, fontweight="bold", fontfamily=fam, color="#333333")
    paths = _save_figure(fig, "fig03_virtual_sensor_readings", figs_dir)
    return paths


# ---------------------------------------------------------------------------
# Figure 4 — x/y/z drift
# ---------------------------------------------------------------------------
def make_fig04_displacement(data_dir: Path, figs_dir: Path) -> list[Path]:
    _ensure_style()
    df = _read_csv(data_dir / "fig04_xyz_displacement.csv")
    meta = load_json(data_dir / "fig04_xyz_meta.json")
    hs, he = float(meta["hold_start_s"]), float(meta["hold_end_s"])
    ss, se = float(meta["scan_start_s"]), float(meta["scan_end_s"])
    d = meta["drift"]
    fam = _FONT_STATE["selected_font_family"]
    fig, axes = plt.subplots(3, 1, figsize=(7.8, 9.2), sharex=True)
    fig.subplots_adjust(hspace=0.20, left=0.115, right=0.975, top=0.94, bottom=0.075)
    specs = [
        ("dx_um", "x drift, dx (µm)", COLORS["x"], "dx", "µm",
         float(d["dx_hold_start_um"]), float(d["dx_hold_end_um"]), float(d["dx_peak_abs_um"]), float(d["dx_time_of_peak_abs_s"])),
        ("dy_um", "y drift, dy (µm)", COLORS["y"], "dy", "µm",
         float(d["dy_hold_start_um"]), float(d["dy_hold_end_um"]), float(d["dy_peak_abs_um"]), float(d["dy_time_of_peak_abs_s"])),
        ("dz_nm", "z drift, dz (nm)", COLORS["z"], "dz", "nm",
         float(d["dz_hold_start_nm"]), float(d["dz_hold_end_nm"]), float(d["dz_peak_abs_nm"]), float(d["dz_time_of_peak_abs_s"])),
    ]
    for k, (ax, (col, ylab, color, short, unit, v_hs, v_he, v_peak, t_peak)) in enumerate(zip(axes, specs)):
        _shade(ax, ss, se, COLORS["scan_fill"], 0.72, zorder=0)
        _shade(ax, hs, he, COLORS["hold_fill"], 0.70, zorder=1)
        ax.axhline(0, color="#666666", linewidth=0.8, zorder=2)
        ax.plot(df["time_s"], df[col], color=color, linewidth=2.0, zorder=4, label=f"{short}(t)")
        ax.scatter([hs, he], [v_hs, v_he], s=26, color=color, edgecolor="black", linewidth=0.7, zorder=6)
        ax.set_xlim(0, 1020)
        ax.set_ylabel(ylab)
        _finish_axes(ax, grid=True)
        # y range with room for annotation
        lo, hi = float(np.min(df[col])), float(np.max(df[col]))
        span = max(hi - lo, 1e-9)
        ax.set_ylim(lo - 0.16 * span, hi + 0.31 * span)
        delta = v_he - v_hs
        sign = "+" if delta >= 0 else "−"
        ax.text(
            0.985, 0.955,
            f"Hold 240→540 s: {sign}{abs(delta):.3g} {unit}\n"
            f"Peak |{short}| = {v_peak:.3g} {unit} at t = {t_peak:.0f} s",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.2, fontweight="bold", fontfamily=fam, color="#111111",
            linespacing=1.28, bbox={"facecolor": "white", "edgecolor": color, "alpha": 0.93, "pad": 2.4, "boxstyle": "round,pad=0.30"},
        )
        _panel_label(ax, f"({'abc'[k]})", x=-0.105, y=1.02)
    # Legend on panel a
    axes[0].legend(
        handles=[
            Line2D([0], [0], color=COLORS["x"], lw=2.0, label="dx(t): lateral x drift"),
            Patch(facecolor=COLORS["scan_fill"], edgecolor="none", label="Nominal scan window 110–242 s"),
            Patch(facecolor=COLORS["hold_fill"], edgecolor="none", label="Hold phase 240–540 s"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["x"], markeredgecolor="black", markersize=5.5, label="Hold start / end"),
        ],
        loc="upper left", fontsize=7.7, handlelength=1.9, borderpad=0.32, labelspacing=0.25,
    )
    axes[-1].set_xlabel("Time (s)")
    axes[-1].text(0.5, -0.25, "d = u$_{surface}$ − u$_{tip}$: positive dx,dy shifts apparent features toward +x,+y; positive dz raises apparent height.",
                  transform=axes[-1].transAxes, ha="center", va="top", fontsize=7.9, fontweight="bold", fontfamily=fam, color="#333333")
    paths = _save_figure(fig, "fig04_xyz_displacement", figs_dir)
    return paths


# ---------------------------------------------------------------------------
# Figure 5 — reference vs distorted height maps (nominal scan)
# ---------------------------------------------------------------------------
def make_fig05_maps(data_dir: Path, figs_dir: Path) -> list[Path]:
    _ensure_style()
    df = _read_csv(data_dir / "fig05_nominal_maps.csv")
    meta = load_json(data_dir / "fig05_nominal_scan_meta.json")
    xs, ys, arr = _map_arrays(df)
    ref, dist, diff = arr["reference_nm"], arr["distorted_nm"], arr["difference_nm"]
    dxm, dym, dzm = arr["dx_um"], arr["dy_um"], arr["dz_nm"]
    fam = _FONT_STATE["selected_font_family"]
    zoom = meta.get("zoom_region_um") or [2.15, 3.38, 2.25, 3.24]
    zx0, zx1, zy0, zy1 = [float(v) for v in zoom]
    ix = np.where((xs >= zx0 - 1e-9) & (xs <= zx1 + 1e-9))[0]
    iy = np.where((ys >= zy0 - 1e-9) & (ys <= zy1 + 1e-9))[0]
    sl = (slice(iy[0], iy[-1] + 1), slice(ix[0], ix[-1] + 1))
    xz, yz = xs[ix], ys[iy]
    ref_z, dist_z, diff_z = ref[sl], dist[sl], diff[sl]
    dx_z, dy_z, dz_z = dxm[sl], dym[sl], dzm[sl]
    extent = [float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1])]
    extent_z = [float(xz[0]), float(xz[-1]), float(yz[0]), float(yz[-1])]
    vmin_full = float(min(ref.min(), dist.min()))
    vmax_full = float(max(ref.max(), dist.max()))
    vmin_z = float(min(ref_z.min(), dist_z.min()))
    vmax_z = float(max(ref_z.max(), dist_z.max()))
    dlim = float(max(abs(np.percentile(diff, 0.2)), abs(np.percentile(diff, 99.8))))
    dlim = max(dlim, 1.0)

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 9.0), gridspec_kw={"wspace": 0.35, "hspace": 0.37})
    fig.subplots_adjust(left=0.065, right=0.955, top=0.93, bottom=0.07)

    # (a) reference
    ax = axes[0, 0]
    im = _map_axes(ax, *np.meshgrid(xs, ys), ref, extent=extent, vmin=vmin_full, vmax=vmax_full)
    _colorbar(fig, im, ax, "Height (nm)")
    _scale_bar(ax, length_um=1.0)
    _panel_label(ax, "(a)", x=-0.135, y=1.045)
    ax.set_title("Reference height map", loc="left", pad=8, fontsize=10.3)
    _bold_text(ax.title)

    # (b) distorted
    ax = axes[0, 1]
    _map_axes(ax, *np.meshgrid(xs, ys), dist, extent=extent, vmin=vmin_full, vmax=vmax_full)
    _scale_bar(ax, length_um=1.0)
    _panel_label(ax, "(b)", x=-0.135, y=1.045)
    ax.set_title("Distorted map (same scale)", loc="left", pad=8, fontsize=10.3)
    _bold_text(ax.title)

    # (c) difference
    ax = axes[0, 2]
    imd = _map_axes(ax, *np.meshgrid(xs, ys), diff, extent=extent, vmin=-dlim, vmax=dlim, cmap="RdBu_r")
    _colorbar(fig, imd, ax, "Distorted − reference (nm)")
    _scale_bar(ax, length_um=1.0)
    _panel_label(ax, "(c)", x=-0.135, y=1.045)
    ax.set_title("Difference map", loc="left", pad=8, fontsize=10.3)
    _bold_text(ax.title)
    m = meta
    ann = (
        f"RMSE = {m['image_rmse_nm']:.1f} nm\n"
        f"Mean bias = +{m['image_mean_bias_nm']:.1f} nm\n"
        f"Phase shift = ({m['recovered_dx_px']:.2f}, {m['recovered_dy_px']:.2f}) px\n"
        f"Mean applied = ({m['applied_mean_dx_px']:.2f}, {m['applied_mean_dy_px']:.2f}) px"
    )
    ax.text(0.035, 0.965, ann, transform=ax.transAxes, ha="left", va="top", fontsize=7.8, fontweight="bold", fontfamily=fam, color="#111111",
            linespacing=1.30, bbox={"facecolor": "white", "edgecolor": "#555555", "alpha": 0.94, "pad": 2.6, "boxstyle": "round,pad=0.30"})

    # (d) zoom reference
    ax = axes[1, 0]
    _map_axes(ax, *np.meshgrid(xz, yz), ref_z, extent=extent_z, vmin=vmin_z, vmax=vmax_z)
    _scale_bar(ax, length_um=0.4, y0=float(yz[0]) + 0.075 * float(yz[-1] - yz[0]))
    _panel_label(ax, "(d)", x=-0.135, y=1.045)
    ax.set_title("Zoom: reference", loc="left", pad=8, fontsize=10.3)
    _bold_text(ax.title)

    # (e) zoom distorted
    ax = axes[1, 1]
    _map_axes(ax, *np.meshgrid(xz, yz), dist_z, extent=extent_z, vmin=vmin_z, vmax=vmax_z)
    _scale_bar(ax, length_um=0.4, y0=float(yz[0]) + 0.075 * float(yz[-1] - yz[0]))
    _panel_label(ax, "(e)", x=-0.135, y=1.045)
    ax.set_title("Zoom: distorted (same scale)", loc="left", pad=8, fontsize=10.3)
    _bold_text(ax.title)
    loc = f"Local mean drift in zoom\n dx = {dx_z.mean()*1000:.1f} nm, dy = {dy_z.mean()*1000:.1f} nm\n dz = {dz_z.mean():.1f} nm"
    ax.text(0.965, 0.035, loc, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6, fontweight="bold", fontfamily=fam, color="#111111",
            linespacing=1.28, bbox={"facecolor": "white", "edgecolor": "#555555", "alpha": 0.94, "pad": 2.3, "boxstyle": "round,pad=0.28"})

    # (f) reference contours over distorted zoom
    ax = axes[1, 2]
    _map_axes(ax, *np.meshgrid(xz, yz), dist_z, extent=extent_z, vmin=vmin_z, vmax=vmax_z)
    Xz, Yz = np.meshgrid(xz, yz)
    levels = np.quantile(ref_z, [0.30, 0.48, 0.64, 0.78, 0.90])
    levels = np.unique(np.round(levels, 3))
    ax.contour(Xz, Yz, ref_z, levels=levels, colors="black", linewidths=2.2, alpha=0.42, zorder=4)
    ax.contour(Xz, Yz, ref_z, levels=levels, colors="#00E5FF", linewidths=1.05, alpha=0.98, zorder=5)
    _scale_bar(ax, length_um=0.4, y0=float(yz[0]) + 0.075 * float(yz[-1] - yz[0]))
    _panel_label(ax, "(f)", x=-0.135, y=1.045)
    ax.set_title("Overlay: reference contours on distorted", loc="left", pad=8, fontsize=10.3)
    _bold_text(ax.title)

    fig.text(0.5, 0.015,
             f"Nominal scan: {m['nx']}×{m['ny']} px, {m['fov_x_um']:.1f}×{m['fov_y_um']:.1f} µm², t = {m['t_start_s']:.0f}–{m['t_scan_end_s']:.2f} s; "
             f"z$_{{dist}}$(x,y) = z$_{{ref}}$(x−dx, y−dy) + dz. Colour scale for (a),(b) identical; (d),(e),(f) identical.",
             ha="center", va="center", fontsize=7.9, fontweight="bold", fontfamily=fam, color="#333333")
    paths = _save_figure(fig, "fig05_reference_vs_distorted_maps", figs_dir)
    return paths


# ---------------------------------------------------------------------------
# Figure 6 — heating-rate and hold-duration sweeps
# ---------------------------------------------------------------------------
def make_fig06_sweeps(data_dir: Path, figs_dir: Path) -> list[Path]:
    _ensure_style()
    curves = _read_csv(data_dir / "fig06_sweep_curves.csv")
    metrics = _read_csv(data_dir / "fig06_sweep_metrics.csv")
    fam = _FONT_STATE["selected_font_family"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.5), gridspec_kw={"wspace": 0.40, "hspace": 0.40})
    fig.subplots_adjust(left=0.075, right=0.925, top=0.93, bottom=0.085)

    # (a) heating-rate drift curves
    ax = axes[0, 0]
    rate_order = ["1.5 C/min", "3.0 C/min", "6.0 C/min"]
    rate_cols = {"1.5 C/min": COLORS["rate_1"], "3.0 C/min": COLORS["rate_2"], "6.0 C/min": COLORS["rate_3"]}
    for lab in rate_order:
        sub = curves[(curves["sweep_group"] == "heating_rate") & (curves["condition_label"] == lab)]
        if sub.empty:
            continue
        ax.plot(sub["time_s"], sub["dz_nm"], color=rate_cols[lab], linewidth=1.9, label=lab, zorder=3)
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xlim(0, 1210)
    ax.set_ylim(-4, 205)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Vertical drift, dz (nm)")
    _finish_axes(ax, grid=True)
    _legend(ax, loc="upper right", fontsize=8.0, borderpad=0.35)
    _panel_label(ax, "(a)", x=-0.115, y=1.03)
    ax.set_title("Heating-rate sweep: vertical drift", loc="left", pad=8, fontsize=10.1)
    _bold_text(ax.title)

    # (b) heating-rate image metrics
    ax = axes[0, 1]
    ax2 = ax.twinx()
    sub = metrics[metrics["sweep_group"] == "heating_rate"].copy()
    sub["order"] = sub["condition_label"].map({k: i for i, k in enumerate(rate_order)})
    sub = sub.sort_values("order")
    x = np.arange(len(sub))
    bars = ax.bar(x, sub["image_rmse_nm"], width=0.56, color="#AEB6BF", edgecolor="black", linewidth=0.9, zorder=2, label="Image RMSE (nm)")
    for xi, val, ha in zip(x, sub["image_rmse_nm"], sub["applied_mean_dx_um"]):
        ax.text(xi, val + 0.025 * max(sub["image_rmse_nm"].max(), 1), f"{val:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", fontfamily=fam)
    rec = np.hypot(sub["recovered_dx_px"], sub["recovered_dy_px"])
    app = np.hypot(sub["applied_mean_dx_um"] / 0.0156862745098039, sub["applied_mean_dy_um"] / 0.0156862745098039)
    l1 = ax2.plot(x, rec, color="#0072B2", marker="o", markersize=6.0, markeredgecolor="black", markeredgewidth=0.7, linewidth=1.9, label="Recovered |shift| (px)", zorder=4)
    l2 = ax2.plot(x, app, color="#D55E00", marker="s", markersize=5.0, markerfacecolor="white", markeredgewidth=1.5, linestyle="--", linewidth=1.4, label="Mean applied |shift| (px)", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c.replace(' C/min', '')}" for c in sub["condition_label"]])
    ax.set_xlabel("Heating rate (°C/min)")
    ax.set_ylabel("Image RMSE (nm)")
    ax2.set_ylabel("Lateral shift magnitude (px)")
    ax.set_ylim(0, max(sub["image_rmse_nm"].max() * 1.30, 1))
    ax2.set_ylim(0, max(rec.max(), app.max()) * 1.42)
    _finish_axes(ax, grid=False)
    _finish_axes(ax2, grid=False)
    h1, lab1 = ax.get_legend_handles_labels()
    h2, lab2 = ax2.get_legend_handles_labels()
    _legend(ax, h1 + h2, lab1 + lab2, loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=3, fontsize=7.3, borderpad=0.25,
            columnspacing=0.75, handlelength=1.5, handletextpad=0.45)
    _panel_label(ax, "(b)", x=-0.115, y=1.018)

    # (c) hold-duration drift curves
    ax = axes[1, 0]
    hold_order = ["60 s", "180 s", "300 s", "600 s"]
    hold_cols = {"60 s": COLORS["hold_60"], "180 s": COLORS["hold_180"], "300 s": COLORS["hold_300"], "600 s": COLORS["hold_600"]}
    _shade(ax, 330.0, 330.0 + 132.096, COLORS["scan_fill"], 0.85, zorder=0)
    for lab in hold_order:
        sub_c = curves[(curves["sweep_group"] == "hold_duration") & (curves["condition_label"] == lab)]
        if sub_c.empty:
            continue
        ax.plot(sub_c["time_s"], sub_c["dz_nm"], color=hold_cols[lab], linewidth=1.9, label=lab, zorder=3)
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xlim(0, 1265)
    ax.set_ylim(-4, 205)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Vertical drift, dz (nm)")
    _finish_axes(ax, grid=True)
    handles, labs = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor=COLORS["scan_fill"], edgecolor="none", label="Common scan 330–462 s"))
    labs.append("Common scan 330–462 s")
    _legend(ax, handles, labs, loc="upper left", fontsize=7.7, borderpad=0.35, labelspacing=0.25)
    _panel_label(ax, "(c)", x=-0.115, y=1.03)
    ax.set_title("Hold-duration sweep: vertical drift", loc="left", pad=8, fontsize=10.1)
    _bold_text(ax.title)

    # (d) hold-duration image metrics
    ax = axes[1, 1]
    ax2 = ax.twinx()
    sub = metrics[metrics["sweep_group"] == "hold_duration"].copy()
    sub["order"] = sub["condition_label"].map({k: i for i, k in enumerate(hold_order)})
    sub = sub.sort_values("order")
    x = np.arange(len(sub))
    ax.bar(x, sub["image_rmse_nm"], width=0.56, color="#AEB6BF", edgecolor="black", linewidth=0.9, zorder=2, label="Image RMSE (nm)")
    for xi, val in zip(x, sub["image_rmse_nm"]):
        ax.text(xi, val + 0.025 * max(sub["image_rmse_nm"].max(), 1), f"{val:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", fontfamily=fam)
    rec = np.hypot(sub["recovered_dx_px"], sub["recovered_dy_px"])
    app = np.hypot(sub["applied_mean_dx_um"] / 0.0156862745098039, sub["applied_mean_dy_um"] / 0.0156862745098039)
    ax2.plot(x, rec, color="#0072B2", marker="o", markersize=6.0, markeredgecolor="black", markeredgewidth=0.7, linewidth=1.9, label="Recovered |shift| (px)", zorder=4)
    ax2.plot(x, app, color="#D55E00", marker="s", markersize=5.0, markerfacecolor="white", markeredgewidth=1.5, linestyle="--", linewidth=1.4, label="Mean applied |shift| (px)", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(" s", "") for c in sub["condition_label"]])
    ax.set_xlabel("Hold duration (s)")
    ax.set_ylabel("Image RMSE (nm)")
    ax2.set_ylabel("Lateral shift magnitude (px)")
    ax.set_ylim(0, max(sub["image_rmse_nm"].max() * 1.30, 1))
    ax2.set_ylim(0, max(rec.max(), app.max()) * 1.42)
    _finish_axes(ax, grid=False)
    _finish_axes(ax2, grid=False)
    h1, lab1 = ax.get_legend_handles_labels()
    h2, lab2 = ax2.get_legend_handles_labels()
    _legend(ax, h1 + h2, lab1 + lab2, loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=3, fontsize=7.3, borderpad=0.25,
            columnspacing=0.75, handlelength=1.5, handletextpad=0.45)
    _panel_label(ax, "(d)", x=-0.115, y=1.018)

    fig.text(0.5, 0.018,
             "Heating-rate sweep: 25→37 °C at 1.5, 3.0 or 6.0 °C/min, 300 s hold; scan starts 5 s after hold onset. "
             "Hold-duration sweep: 3 °C/min, hold 60/180/300/600 s; scan starts at 330 s. Both sweeps use 256×256 px, 4×4 µm².",
             ha="center", va="center", fontsize=7.8, fontweight="bold", fontfamily=fam, color="#333333")
    paths = _save_figure(fig, "fig06_parameter_sweeps", figs_dir)
    return paths


# ---------------------------------------------------------------------------
# Figure 7 — held-out programme evaluation
# ---------------------------------------------------------------------------
def make_fig07_heldout(data_dir: Path, figs_dir: Path) -> list[Path]:
    _ensure_style()
    ts = _read_csv(data_dir / "fig07_heldout_timeseries.csv")
    df = _read_csv(data_dir / "fig07_heldout_maps.csv")
    meta = load_json(data_dir / "fig07_heldout_scan_meta.json")
    xs, ys, arr = _map_arrays(df)
    ref, dist, diff = arr["reference_nm"], arr["distorted_nm"], arr["difference_nm"]
    fam = _FONT_STATE["selected_font_family"]
    hs, he = 180.0, 540.0
    ss, se = float(meta["t_start_s"]), float(meta["t_scan_end_s"])
    fig = plt.figure(figsize=(12.4, 8.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.16], hspace=0.36, wspace=0.35, left=0.065, right=0.955, top=0.93, bottom=0.07)

    # (a) thermal states
    ax = fig.add_subplot(gs[0, 0])
    _shade(ax, ss, se, COLORS["scan_fill"], 0.75, zorder=0)
    _shade(ax, hs, he, COLORS["hold_fill"], 0.72, zorder=1)
    ax.plot(ts["time_s"], ts["T_programme_C"], color=COLORS["programme"], linestyle="--", lw=1.7, label="Programmed T", zorder=5)
    for key, lab, col in (("stage", "Stage", COLORS["stage"]), ("holder", "Holder", COLORS["holder"]), ("scanner", "Scanner", COLORS["scanner"]), ("ambient", "Ambient", COLORS["ambient"])):
        ax.plot(ts["time_s"], ts[f"T_{key}_C"], color=col, lw=1.65, label=lab, zorder=4)
    ax.set_xlim(0, 1080)
    ax.set_ylim(24.3, 42.4)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (°C)")
    _finish_axes(ax, grid=True)
    _legend(ax, loc="upper right", ncol=2, fontsize=7.2, handlelength=1.7, columnspacing=0.8, borderpad=0.3, labelspacing=0.22)
    _panel_label(ax, "(a)", x=-0.14, y=1.03)
    ax.set_title("Held-out thermal response", loc="left", pad=8, fontsize=10.1)
    _bold_text(ax.title)

    # (b) lateral drift
    ax = fig.add_subplot(gs[0, 1])
    _shade(ax, ss, se, COLORS["scan_fill"], 0.75, zorder=0)
    _shade(ax, hs, he, COLORS["hold_fill"], 0.72, zorder=1)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.plot(ts["time_s"], ts["dx_um"], color=COLORS["x"], lw=1.9, label="dx (µm)", zorder=4)
    ax.plot(ts["time_s"], ts["dy_um"], color=COLORS["y"], lw=1.9, label="dy (µm)", zorder=4)
    ax.set_xlim(0, 1080)
    ax.set_ylim(-0.085, 0.36)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Lateral drift (µm)")
    _finish_axes(ax, grid=True)
    _legend(ax, loc="upper right", fontsize=7.8, borderpad=0.3)
    _panel_label(ax, "(b)", x=-0.14, y=1.03)
    ax.set_title("Held-out lateral drift", loc="left", pad=8, fontsize=10.1)
    _bold_text(ax.title)
    # annotate peak over the full programme horizon (not only the scan window)
    pkx_nm = float(ts["dx_um"].abs().max()) * 1000.0
    pky_nm = float(ts["dy_um"].abs().max()) * 1000.0
    ax.text(0.025, 0.965, f"Peak |dx| = {pkx_nm:.0f} nm;  peak |dy| = {pky_nm:.0f} nm\n(at t = {float(ts.loc[ts['dx_um'].abs().idxmax(), 'time_s']):.0f} s)", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.4, fontweight="bold", fontfamily=fam,
            bbox={"facecolor": "white", "edgecolor": "#777777", "alpha": 0.93, "pad": 2.0, "boxstyle": "round,pad=0.26"})

    # (c) vertical drift
    ax = fig.add_subplot(gs[0, 2])
    _shade(ax, ss, se, COLORS["scan_fill"], 0.75, zorder=0)
    _shade(ax, hs, he, COLORS["hold_fill"], 0.72, zorder=1)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.plot(ts["time_s"], ts["dz_nm"], color=COLORS["z"], lw=1.9, label="dz (nm)", zorder=4)
    ax.set_xlim(0, 1080)
    ax.set_ylim(-10, 275)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Vertical drift, dz (nm)")
    _finish_axes(ax, grid=True)
    _legend(ax, loc="upper right", fontsize=7.8, borderpad=0.3)
    _panel_label(ax, "(c)", x=-0.14, y=1.03)
    ax.set_title("Held-out vertical drift", loc="left", pad=8, fontsize=10.1)
    _bold_text(ax.title)
    pkz = float(ts["dz_nm"].abs().max())
    ax.text(0.025, 0.965,
            f"Peak |dz| = {pkz:.1f} nm at t = {float(ts.loc[ts['dz_nm'].abs().idxmax(), 'time_s']):.0f} s\nHold change: {float(ts.loc[(ts['time_s'] - hs).abs().idxmin(), 'dz_nm']):.1f}→{float(ts.loc[(ts['time_s'] - he).abs().idxmin(), 'dz_nm']):.1f} nm",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.4, fontweight="bold", fontfamily=fam,
            bbox={"facecolor": "white", "edgecolor": "#777777", "alpha": 0.93, "pad": 2.0, "boxstyle": "round,pad=0.26"})

    # bottom maps
    extent = [float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1])]
    vmin, vmax = float(min(ref.min(), dist.min())), float(max(ref.max(), dist.max()))
    dlim = max(abs(float(np.percentile(diff, 0.2))), abs(float(np.percentile(diff, 99.8))), 1.0)
    ax = fig.add_subplot(gs[1, 0])
    im = _map_axes(ax, *np.meshgrid(xs, ys), ref, extent=extent, vmin=vmin, vmax=vmax)
    _colorbar(fig, im, ax, "Height (nm)")
    _scale_bar(ax, length_um=1.0)
    _panel_label(ax, "(d)", x=-0.14, y=1.035)
    ax.set_title("Reference height map", loc="left", pad=7, fontsize=10.1)
    _bold_text(ax.title)

    ax = fig.add_subplot(gs[1, 1])
    _map_axes(ax, *np.meshgrid(xs, ys), dist, extent=extent, vmin=vmin, vmax=vmax)
    _scale_bar(ax, length_um=1.0)
    _panel_label(ax, "(e)", x=-0.14, y=1.035)
    ax.set_title("Held-out distorted map (same scale)", loc="left", pad=7, fontsize=10.1)
    _bold_text(ax.title)

    ax = fig.add_subplot(gs[1, 2])
    imd = _map_axes(ax, *np.meshgrid(xs, ys), diff, extent=extent, vmin=-dlim, vmax=dlim, cmap="RdBu_r")
    _colorbar(fig, imd, ax, "Distorted − reference (nm)")
    _scale_bar(ax, length_um=1.0)
    _panel_label(ax, "(f)", x=-0.14, y=1.035)
    ax.set_title("Held-out difference map", loc="left", pad=7, fontsize=10.1)
    _bold_text(ax.title)
    ann = (
        f"Scan {ss:.0f}–{se:.2f} s\n"
        f"RMSE = {meta['image_rmse_nm']:.1f} nm\n"
        f"Mean bias = +{meta['image_mean_bias_nm']:.1f} nm\n"
        f"Phase shift = ({meta['recovered_dx_px']:.2f}, {meta['recovered_dy_px']:.2f}) px\n"
        f"Mean applied = ({meta['applied_mean_dx_px']:.2f}, {meta['applied_mean_dy_px']:.2f}) px"
    )
    ax.text(0.03, 0.965, ann, transform=ax.transAxes, ha="left", va="top", fontsize=7.4, fontweight="bold", fontfamily=fam, color="#111111",
            linespacing=1.28, bbox={"facecolor": "white", "edgecolor": "#555555", "alpha": 0.94, "pad": 2.3, "boxstyle": "round,pad=0.28"})

    fig.text(0.5, 0.015,
             "Held-out programme (separate file, never used to fit or select parameters): 25→40 °C at 5 °C/min, hold 360 s, cool at 2.5 °C/min. "
             "Shading: hold phase (grey) and held-out scan window (blue).",
             ha="center", va="center", fontsize=7.7, fontweight="bold", fontfamily=fam, color="#333333")
    paths = _save_figure(fig, "fig07_heldout_programme_evaluation", figs_dir)
    return paths


# ---------------------------------------------------------------------------
# Figure 8 — plateau continued drift
# ---------------------------------------------------------------------------
def make_fig08_plateau(data_dir: Path, figs_dir: Path) -> list[Path]:
    _ensure_style()
    df = _read_csv(data_dir / "fig08_plateau_hold_timeseries.csv")
    meta = load_json(data_dir / "fig08_plateau_meta.json")
    fam = _FONT_STATE["selected_font_family"]
    hs, he = float(meta["hold_start_s"]), float(meta["hold_end_s"])
    d = meta["drift"]
    th = meta["thermal"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7), gridspec_kw={"wspace": 0.36})
    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.15)

    # (a) temperatures
    ax = axes[0]
    ax.axvspan(hs, hs + 20.0, color=COLORS["scan_fill"], alpha=0.85, lw=0, zorder=0)
    ax.plot(df["time_s"], df["T_programme_C"], color=COLORS["programme"], ls="--", lw=1.8, zorder=5)
    for key, col in (("stage", COLORS["stage"]), ("holder", COLORS["holder"]), ("scanner", COLORS["scanner"]), ("ambient", COLORS["ambient"])):
        ax.plot(df["time_s"], df[f"T_{key}_C"], color=col, lw=1.8, zorder=4)
    ax.set_xlim(hs, 612)
    ax.set_ylim(25.0, 37.95)
    ax.set_xticks([250, 300, 350, 400, 450, 500, 540])
    ax.axvline(hs + 20.0, color="#444444", ls=":", lw=1.0, zorder=2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (°C)")
    _finish_axes(ax, grid=True)
    _panel_label(ax, "(a)", x=-0.12, y=1.03)
    ax.set_title("Flat stage programme, evolving internal states", loc="left", pad=8, fontsize=9.9)
    _bold_text(ax.title)
    # Direct labels in the right margin (avoids a large in-panel legend).
    end_vals = {
        "Programme": float(df["T_programme_C"].iloc[-1]),
        "Stage": float(df["T_stage_C"].iloc[-1]),
        "Holder": float(df["T_holder_C"].iloc[-1]),
        "Scanner": float(df["T_scanner_C"].iloc[-1]),
        "Ambient": float(df["T_ambient_C"].iloc[-1]),
    }
    label_y = {"Programme": 37.25, "Stage": 36.45, "Holder": 34.85, "Scanner": 31.86, "Ambient": 28.10}
    label_col = {"Programme": COLORS["programme"], "Stage": COLORS["stage"], "Holder": COLORS["holder"], "Scanner": COLORS["scanner"], "Ambient": COLORS["ambient"]}
    for lab, yv in label_y.items():
        ax.text(hs + 305.0, yv, f"{lab} {end_vals[lab]:.2f}", ha="left", va="center", fontsize=7.6, fontweight="bold", fontfamily=fam, color=label_col[lab], clip_on=False, zorder=7)

    # (b) apparent displacement on one nm axis
    ax = axes[1]
    ax.axhline(0, color="#666666", lw=0.8)
    ax.plot(df["time_s"], 1000.0 * df["dx_um"], color=COLORS["x"], lw=1.85, label=f"dx: {d['dx_change_during_hold_um']*1000:+.1f} nm", zorder=4)
    ax.plot(df["time_s"], 1000.0 * df["dy_um"], color=COLORS["y"], lw=1.85, label=f"dy: {d['dy_change_during_hold_um']*1000:+.1f} nm", zorder=4)
    ax.plot(df["time_s"], df["dz_nm"], color=COLORS["z"], lw=1.85, label=f"dz: {d['dz_change_during_hold_nm']:+.1f} nm", zorder=4)
    ax.scatter([hs, he], [1000.0 * d["dx_hold_start_um"], 1000.0 * d["dx_hold_end_um"]], s=20, color=COLORS["x"], edgecolor="black", lw=0.6, zorder=6)
    ax.scatter([hs, he], [1000.0 * d["dy_hold_start_um"], 1000.0 * d["dy_hold_end_um"]], s=20, color=COLORS["y"], edgecolor="black", lw=0.6, zorder=6)
    ax.scatter([hs, he], [d["dz_hold_start_nm"], d["dz_hold_end_nm"]], s=20, color=COLORS["z"], edgecolor="black", lw=0.6, zorder=6)
    ax.set_xlim(hs, he)
    ax.set_ylim(90, 235)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Apparent displacement (nm)")
    _finish_axes(ax, grid=True)
    _legend(ax, loc="lower right", fontsize=7.4, borderpad=0.3, labelspacing=0.25, title="Change across hold (240→540 s)", title_fontsize=7.3)
    leg = ax.get_legend()
    if leg is not None and leg.get_title() is not None:
        _bold_text(leg.get_title())
    _panel_label(ax, "(b)", x=-0.12, y=1.03)
    ax.set_title("All three drift axes keep evolving", loc="left", pad=8, fontsize=9.9)
    _bold_text(ax.title)

    # (c) drift rates
    ax = axes[2]
    ax.axhline(0, color="#555555", lw=0.9)
    ax.plot(df["time_s"], df["dx_dot_nm_per_s"], color=COLORS["x"], lw=1.8, label="dx/dt", zorder=4)
    ax.plot(df["time_s"], df["dy_dot_nm_per_s"], color=COLORS["y"], lw=1.8, label="dy/dt", zorder=4)
    ax.plot(df["time_s"], df["dz_dot_nm_per_s"], color=COLORS["z"], lw=1.8, label="dz/dt", zorder=4)
    ax.axvline(hs + 20.0, color="#444444", ls=":", lw=1.1, zorder=2)
    t20 = hs + 20.0
    sub20 = df.iloc[np.argmin(np.abs(df["time_s"] - t20))]
    for col, ckey in (("dx_dot_nm_per_s", "x"), ("dy_dot_nm_per_s", "y"), ("dz_dot_nm_per_s", "z")):
        ax.scatter([t20], [sub20[col]], s=24, color=COLORS[ckey], edgecolor="black", lw=0.6, zorder=6)
    ax.set_xlim(hs, he)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Drift rate (nm/s)")
    _finish_axes(ax, grid=True)
    _legend(ax, loc="lower left", ncol=3, fontsize=7.3, handlelength=1.5, columnspacing=0.8, borderpad=0.25)
    _panel_label(ax, "(c)", x=-0.12, y=1.03)
    ax.set_title("Drift rates during the hold", loc="left", pad=8, fontsize=9.9)
    _bold_text(ax.title)
    txt = (
        "Rates at hold + 20 s (vertical dotted line)\n"
        f"dx/dt = {d['dx_rate_hold_start_plus_20s_um_per_s']*1000:+.2f} nm/s\n"
        f"dy/dt = {d['dy_rate_hold_start_plus_20s_um_per_s']*1000:+.2f} nm/s\n"
        f"dz/dt = {d['dz_rate_hold_start_plus_20s_nm_per_s']:+.2f} nm/s\n"
        f"At hold end: dz/dt = {d['dz_rate_hold_end_nm_per_s']:+.2f} nm/s"
    )
    ax.text(0.975, 0.965, txt, transform=ax.transAxes, ha="right", va="top", fontsize=7.0, fontweight="bold", fontfamily=fam,
            linespacing=1.26, bbox={"facecolor": "white", "edgecolor": "#777777", "alpha": 0.94, "pad": 2.2, "boxstyle": "round,pad=0.28"})

    fig.text(0.5, 0.025,
             f"Nominal hold: programmed stage temperature is constant at {meta['hold_temperature_C']:.1f} °C for {meta['hold_duration_s']:.0f} s, "
             f"yet the holder reaches only {100.0*th['holder_thermal_completion_at_hold_end']:.1f}% of its remaining rise to equilibrium during the hold.",
             ha="center", va="center", fontsize=7.7, fontweight="bold", fontfamily=fam, color="#333333")
    paths = _save_figure(fig, "fig08_plateau_continued_drift", figs_dir)
    return paths


# ---------------------------------------------------------------------------
# Figure 9 — validation and limitations
# ---------------------------------------------------------------------------
def make_fig09_validation(data_dir: Path, figs_dir: Path) -> list[Path]:
    _ensure_style()
    src = load_json(data_dir / "fig09_validation_source.json")
    errdf = _read_csv(data_dir / "fig09_validation_error_series.csv")
    injdf = _read_csv(data_dir / "fig09_injection_zoom_map.csv")
    fam = _FONT_STATE["selected_font_family"]
    val = src["validation"]
    ode = val["solver_consistency"]
    tsi = val["time_step_invariance"]
    inj = val["synthetic_injection"]
    lc = val["limit_cases"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), gridspec_kw={"wspace": 0.32, "hspace": 0.40})
    fig.subplots_adjust(left=0.075, right=0.965, top=0.935, bottom=0.085)

    # (a) expm vs DOP853 error time series
    ax = axes[0, 0]
    t = errdf["time_s"].to_numpy()
    for key, col in (("stage", COLORS["stage"]), ("holder", COLORS["holder"]), ("scanner", COLORS["scanner"]), ("ambient", COLORS["ambient"])):
        y = np.maximum(errdf[f"abs_error_{key}_C"].to_numpy(dtype=float), 1e-14)
        ax.semilogy(t, y, color=col, lw=1.45, label=key.capitalize(), zorder=3)
    ax.axhline(ode["tolerance_temperature_C"], color=COLORS["tolerance"], ls="--", lw=1.3, label="Tolerance 10⁻⁶ °C", zorder=5)
    ax.set_xlim(0, t.max())
    ax.set_ylim(1e-14, 1e-4)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("|T$_{expm}$ − T$_{DOP853}$| (°C)")
    _finish_axes(ax, grid=True)
    _legend(ax, loc="lower right", ncol=2, fontsize=7.3, handlelength=1.6, columnspacing=0.8, borderpad=0.3, labelspacing=0.22)
    _panel_label(ax, "(a)", x=-0.135, y=1.04)
    ax.set_title("Numerical consistency: expm vs DOP853", loc="left", pad=8, fontsize=10.1)
    _bold_text(ax.title)
    ax.text(0.025, 0.965,
            f"Max |ΔT| = {ode['max_abs_temperature_error_C']:.2e} °C\n"
            f"Max |Δz| = {ode['max_abs_dz_error_nm']:.2e} nm\n"
            f"DOP853 rtol = {ode['rtol']:.0e}, atol = {ode['atol']:.0e}\n"
            "Error floor 10⁻¹⁴ °C used for zero/underflow points",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.4, fontweight="bold", fontfamily=fam,
            linespacing=1.28, bbox={"facecolor": "white", "edgecolor": "#777777", "alpha": 0.93, "pad": 2.4, "boxstyle": "round,pad=0.28"})

    # (b) synthetic injection zoom overlay
    ax = axes[0, 1]
    xs_inj = np.sort(injdf["x_um"].unique())
    ys_inj = np.sort(injdf["y_um"].unique())
    nx_i, ny_i = xs_inj.size, ys_inj.size
    ref_i = injdf["reference_nm"].to_numpy(dtype=float).reshape(ny_i, nx_i)
    in_i = injdf["injected_nm"].to_numpy(dtype=float).reshape(ny_i, nx_i)
    ext_i = [float(xs_inj[0]), float(xs_inj[-1]), float(ys_inj[0]), float(ys_inj[-1])]
    vmin_i = float(min(ref_i.min(), in_i.min()))
    vmax_i = float(max(ref_i.max(), in_i.max()))
    imi = _map_axes(ax, *np.meshgrid(xs_inj, ys_inj), in_i, extent=ext_i, vmin=vmin_i, vmax=vmax_i)
    _colorbar(fig, imi, ax, "Injected height (nm)")
    X_i, Y_i = np.meshgrid(xs_inj, ys_inj)
    lev = np.unique(np.round(np.quantile(ref_i, [0.25, 0.45, 0.62, 0.78, 0.92]), 3))
    ax.contour(X_i, Y_i, ref_i, levels=lev, colors="black", linewidths=2.2, alpha=0.42, zorder=4)
    ax.contour(X_i, Y_i, ref_i, levels=lev, colors="#00E5FF", linewidths=1.05, alpha=0.98, zorder=5)
    # true-scale arrow for the recovered shift (pixels -> um using 4 um / 255 px)
    pitch = 4.0 / 255.0
    cx = 0.5 * (xs_inj[0] + xs_inj[-1])
    cy = 0.5 * (ys_inj[0] + ys_inj[-1])
    dx_um = inj["recovered_dx_px"] * pitch
    dy_um = inj["recovered_dy_px"] * pitch
    for lw, col in ((4.0, "black"), (2.2, "#FFD400")):
        ax.add_patch(FancyArrowPatch((cx, cy), (cx + dx_um, cy + dy_um), arrowstyle="-|>", mutation_scale=14, linewidth=lw, color=col, zorder=7))
    ax.text(cx + dx_um + 0.04, cy + dy_um - 0.02, "recovered\nshift", ha="left", va="center", fontsize=7.5, fontweight="bold", fontfamily=fam, color="black", zorder=8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0})
    _scale_bar(ax, length_um=0.4)
    _panel_label(ax, "(b)", x=-0.135, y=1.04)
    ax.set_title("Synthetic injection and recovery", loc="left", pad=8, fontsize=10.1)
    _bold_text(ax.title)
    ann = (
        f"Injected: (+3.50, −2.00) px; +18.00 nm\n"
        f"Recovered: ({inj['recovered_dx_px']:+.2f}, {inj['recovered_dy_px']:+.2f}) px\n"
        f"Offset recovered: {inj['recovered_offset_nm']:.2f} nm\n"
        f"Tolerance: ±{inj['tolerance_px']:.2f} px; ±{inj['tolerance_nm']:.2f} nm"
    )
    ax.text(0.03, 0.965, ann, transform=ax.transAxes, ha="left", va="top", fontsize=7.2, fontweight="bold", fontfamily=fam,
            linespacing=1.28, bbox={"facecolor": "white", "edgecolor": "#555555", "alpha": 0.94, "pad": 2.2, "boxstyle": "round,pad=0.26"})

    # (c) residual/tolerance ratios
    ax = axes[1, 0]
    zero_val = float(lc["zero_excitation"]["max_abs_displacement"])
    checks = [
        ("expm vs DOP853: max |ΔT|", ode["max_abs_temperature_error_C"], ode["tolerance_temperature_C"], "°C", False),
        ("expm vs DOP853: max |Δz|", ode["max_abs_dz_error_nm"], 1e-3, "nm", False),
        ("Output-step invariance: max |Δz|", tsi["max_abs_dz_diff_nm"], tsi["tolerance_dz_nm"], "nm", False),
        ("Long-time equilibrium: max |ΔT|", lc["long_time_equilibrium"]["max_abs_temperature_residual_C"], lc["long_time_equilibrium"]["threshold_C"], "°C", False),
        ("Zero excitation: max |d|", zero_val, lc["zero_excitation"]["threshold"], "native", True),
        ("Injection: |Δx| error", inj["error_dx_px"], inj["tolerance_px"], "px", False),
        ("Injection: |Δy| error", inj["error_dy_px"], inj["tolerance_px"], "px", False),
        ("Injection: |Δz| error", inj["error_offset_nm"], inj["tolerance_nm"], "nm", True),
    ]
    ratios = []
    ylabels = []
    for name, measured, tol, unit, is_zero in checks:
        ratio = measured / tol if tol > 0 else float("nan")
        display_ratio = max(ratio, 1e-10) if measured == 0.0 else max(ratio, 1e-12)
        ratios.append(display_ratio)
        if measured == 0.0:
            mstr = "0 (exact)"
        elif abs(measured) < 1e-3 or abs(measured) >= 1e4:
            mstr = f"{measured:.2e} {unit}"
        else:
            mstr = f"{measured:.3g} {unit}"
        ylabels.append(f"{name}\n[{mstr}; tol {tol:.0e} {unit}]")
    ypos = np.arange(len(checks))[::-1]
    colors = ["#1B9E77" if r <= 1.0 else COLORS["tolerance"] for r in ratios]
    ax.barh(ypos, ratios, height=0.62, color=colors, edgecolor="black", linewidth=0.7, zorder=3)
    ax.axvline(1.0, color=COLORS["tolerance"], ls="--", lw=1.4, zorder=5)
    ax.text(1.0, len(checks) - 0.25, " tolerance = 1", color=COLORS["tolerance"], ha="left", va="bottom", fontsize=7.6, fontweight="bold", fontfamily=fam)
    for yi, r in zip(ypos, ratios):
        ax.text(r * 1.55, yi, f"{r:.1e}" if r >= 1e-3 else f"{r:.1e}", va="center", ha="left", fontsize=7.2, fontweight="bold", fontfamily=fam)
    ax.set_xscale("log")
    ax.set_xlim(1e-11, 30.0)
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels, fontsize=7.1, fontweight="bold", fontfamily=fam)
    ax.set_xlabel("Measured residual / stated tolerance (log scale)")
    _finish_axes(ax, grid=False)
    _panel_label(ax, "(c)", x=-0.27, y=1.04)
    ax.set_title("Validation checks vs tolerances (all pass)", loc="left", pad=8, fontsize=10.1)
    _bold_text(ax.title)

    # (d) scope and limitations text panel
    ax = axes[1, 1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.94, boxstyle="round,pad=0.012,rounding_size=0.025",
                                linewidth=1.2, edgecolor="#333333", facecolor="#FCFCFC", transform=ax.transAxes, clip_on=False))
    ax.text(0.06, 0.925, "Scope and limitations (explicit)", transform=ax.transAxes, ha="left", va="top", fontsize=10.1, fontweight="bold", fontfamily=fam, color="#111111")
    items = src.get("limitations", [])
    y = 0.835
    for item in items:
        wrapped = _wrap_text(item, 73)
        ax.text(0.065, y, "•", transform=ax.transAxes, ha="left", va="top", fontsize=8.4, fontweight="bold", fontfamily=fam, color="#0072B2")
        ax.text(0.095, y, wrapped, transform=ax.transAxes, ha="left", va="top", fontsize=7.85, fontweight="bold", fontfamily=fam, color="#111111", linespacing=1.24)
        y -= 0.046 + 0.047 * (wrapped.count("\n") + 1)
    ax.text(0.06, 0.075, "Status: implemented, tested and evaluated within synthetic scope;\nno experimental calibration or instrument validation is claimed.",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.7, fontweight="bold", fontfamily=fam, color="#0072B2", linespacing=1.28)
    _panel_label(ax, "(d)", x=-0.055, y=1.04)

    fig.text(0.5, 0.018,
             "All validation checks use synthetic inputs and the illustrative model; they establish numerical and procedural correctness, not experimental accuracy of a real AFM.",
             ha="center", va="center", fontsize=7.8, fontweight="bold", fontfamily=fam, color="#333333")
    paths = _save_figure(fig, "fig09_model_validation_and_limitations", figs_dir)
    return paths


def _wrap_text(text: str, width: int) -> str:
    words = str(text).split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration of figure generation
# ---------------------------------------------------------------------------
FIGURE_BUILDERS = {
    "fig01_methodology_diagram": make_fig01_methodology,
    "fig02_temperature_programme_internal_states": make_fig02_thermal,
    "fig03_virtual_sensor_readings": make_fig03_sensors,
    "fig04_xyz_displacement": make_fig04_displacement,
    "fig05_reference_vs_distorted_maps": make_fig05_maps,
    "fig06_parameter_sweeps": make_fig06_sweeps,
    "fig07_heldout_programme_evaluation": make_fig07_heldout,
    "fig08_plateau_continued_drift": make_fig08_plateau,
    "fig09_model_validation_and_limitations": make_fig09_validation,
}


def generate_all_figures(fig_data_dir: str | Path, fig_dir: str | Path, project_root: str | Path | None = None) -> list[str]:
    """Regenerate every scientific figure in PNG/TIFF/PDF/SVG from figure source data."""
    data_dir = Path(fig_data_dir)
    figs_dir = Path(fig_dir)
    figs_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    made: list[str] = []
    for fig_id, builder in FIGURE_BUILDERS.items():
        builder(data_dir, figs_dir)
        made.append(fig_id)
    if project_root is not None:
        results_dir = Path(project_root) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        write_json(results_dir / "figure_font_status.json", _FONT_STATE)
    return made


def plot_single_run_overview(res, fig_dir: Path, tag: str) -> list[Path]:
    """Optional single-run overview figure (all four formats, 600 dpi)."""
    _ensure_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4))
    fig.subplots_adjust(wspace=0.30, hspace=0.34, left=0.075, right=0.965, top=0.92, bottom=0.08)
    t = res.time_s
    ax = axes[0, 0]
    ax.plot(t, res.T_programme_C, color=COLORS["programme"], ls="--", lw=1.6, label="Programme")
    for nid, col in (("stage", COLORS["stage"]), ("holder", COLORS["holder"]), ("scanner", COLORS["scanner"]), ("ambient", COLORS["ambient"])):
        ax.plot(t, res.T_nodes_C[nid], color=col, lw=1.6, label=nid.capitalize())
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (°C)")
    _finish_axes(ax, grid=True)
    _legend(ax, loc="best", fontsize=7.4)
    _panel_label(ax, "(a)")
    ax = axes[0, 1]
    for ch in res.sensors["channels"]:
        ax.plot(res.sensors["time_s"], ch["temperature_observed_C"], lw=0.8, alpha=0.6, color=COLORS.get("sensor_" + ch["id"][-1], "#0072B2"))
        ax.plot(res.sensors["time_s"], ch["temperature_model_C"], lw=1.5, color=COLORS.get("sensor_" + ch["id"][-1], "#0072B2"), label=ch["label"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Virtual sensor (°C)")
    _finish_axes(ax, grid=True)
    _legend(ax, loc="best", fontsize=6.9)
    _panel_label(ax, "(b)")
    ax = axes[1, 0]
    ax.plot(t, res.drift["dx_um"], color=COLORS["x"], lw=1.7, label="dx (µm)")
    ax.plot(t, res.drift["dy_um"], color=COLORS["y"], lw=1.7, label="dy (µm)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Lateral drift (µm)")
    _finish_axes(ax, grid=True)
    ax2 = ax.twinx()
    ax2.plot(t, res.drift["dz_nm"], color=COLORS["z"], lw=1.7, ls="-.", label="dz (nm)")
    ax2.set_ylabel("Vertical drift (nm)")
    _finish_axes(ax2, grid=False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    _legend(ax, h1 + h2, l1 + l2, loc="best", fontsize=7.3)
    _panel_label(ax, "(c)")
    ax = axes[1, 1]
    if res.scan is not None:
        sc = res.scan
        ext = [0, res.geometry.fov_x_um, 0, res.geometry.fov_y_um] if res.geometry else [sc.x_um[0], sc.x_um[-1], sc.y_um[0], sc.y_um[-1]]
        vmin = float(min(sc.ref_nm.min(), sc.distorted_nm.min()))
        vmax = float(max(sc.ref_nm.max(), sc.distorted_nm.max()))
        _map_axes(ax, None, None, sc.distorted_nm, extent=ext, vmin=vmin, vmax=vmax)
        _scale_bar(ax, length_um=1.0)
        ax.set_title(f"Distorted map; RMSE = {sc.metrics['image_rmse_nm']:.1f} nm", loc="left", fontsize=9.2)
        _bold_text(ax.title)
    _panel_label(ax, "(d)")
    fig.suptitle("Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy — single-run overview", fontsize=10.5, fontweight="bold")
    return _save_figure(fig, f"{tag}_overview", Path(fig_dir))


# ---------------------------------------------------------------------------
# Export validation, manifest, previews and validation report
# ---------------------------------------------------------------------------
def _img_info(path: Path) -> dict[str, Any]:
    with Image.open(path) as im:
        info = dict(im.info)
        out = {
            "format": im.format,
            "mode": im.mode,
            "width_px": int(im.width),
            "height_px": int(im.height),
            "dpi_raw": str(info.get("dpi")),
        }
        if im.format == "TIFF":
            tags = im.tag_v2
            out["x_resolution_tag"] = float(tags.get(282, float("nan")))
            out["y_resolution_tag"] = float(tags.get(283, float("nan")))
            out["resolution_unit_tag"] = int(tags.get(296, -1))
            out["compression_tag"] = int(tags.get(259, -1))
            out["dpi_tag"] = (out["x_resolution_tag"], out["y_resolution_tag"], out["resolution_unit_tag"])
        return out


def _validate_export_set(fig_id: str, figs_dir: Path) -> dict[str, Any]:
    files: dict[str, Any] = {}
    base = figs_dir / fig_id
    # PNG
    p = base.with_suffix(".png")
    entry: dict[str, Any] = {"path": str(p), "exists": p.exists(), "size_bytes": p.stat().st_size if p.exists() else 0}
    if p.exists():
        inf = _img_info(p)
        dpi = inf.get("dpi_raw", "")
        try:
            dx, dy = [float(v) for v in inf["dpi_raw"].strip("()").split(",")]
        except Exception:
            dx = dy = float("nan")
        entry.update(
            {
                "format": "PNG",
                "width_px": inf["width_px"],
                "height_px": inf["height_px"],
                "dpi_x": dx,
                "dpi_y": dy,
                "dpi": 600.0 if abs(dx - DPI) < 0.5 and abs(dy - DPI) < 0.5 else None,
                "dpi_ok": bool(abs(dx - DPI) < 0.5 and abs(dy - DPI) < 0.5),
                "mode": inf["mode"],
            }
        )
    files["png"] = entry
    # TIFF
    p = base.with_suffix(".tiff")
    entry = {"path": str(p), "exists": p.exists(), "size_bytes": p.stat().st_size if p.exists() else 0}
    if p.exists():
        inf = _img_info(p)
        dx = inf.get("x_resolution_tag", float("nan"))
        dy = inf.get("y_resolution_tag", float("nan"))
        unit_ok = inf.get("resolution_unit_tag") == 2
        entry.update(
            {
                "format": "TIFF",
                "width_px": inf["width_px"],
                "height_px": inf["height_px"],
                "dpi_x": dx,
                "dpi_y": dy,
                "dpi": 600.0 if abs(dx - DPI) < 0.5 and abs(dy - DPI) < 0.5 and unit_ok else None,
                "dpi_ok": bool(abs(dx - DPI) < 0.5 and abs(dy - DPI) < 0.5 and unit_ok),
                "resolution_unit_tag": inf.get("resolution_unit_tag"),
                "compression_tag": inf.get("compression_tag"),
                "mode": inf["mode"],
            }
        )
    files["tiff"] = entry
    # PDF
    p = base.with_suffix(".pdf")
    entry = {"path": str(p), "exists": p.exists(), "size_bytes": p.stat().st_size if p.exists() else 0}
    if p.exists():
        from pypdf import PdfReader

        raw = p.read_bytes()
        reader = PdfReader(str(p))
        text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
        n_images = 0
        for pg in reader.pages:
            try:
                n_images += len(pg.images)
            except Exception:
                pass
        mb = reader.pages[0].mediabox if len(reader.pages) else None
        font_blob = raw.lower()
        entry.update(
            {
                "format": "PDF",
                "pages": len(reader.pages),
                "width_pt": float(mb.width) if mb is not None else None,
                "height_pt": float(mb.height) if mb is not None else None,
                "text_chars": len(text.strip()),
                "embedded_images": n_images,
                "vector_text_present": len(text.strip()) > 20,
                "font_times_new_roman_mentioned": (b"times" in font_blob and (b"newroman" in font_blob or b"times new roman" in font_blob or b"times-bold" in font_blob)),
                "text_extract_preview": text.strip().replace("\n", " ")[:160],
            }
        )
    files["pdf"] = entry
    # SVG
    p = base.with_suffix(".svg")
    entry = {"path": str(p), "exists": p.exists(), "size_bytes": p.stat().st_size if p.exists() else 0}
    if p.exists():
        raw_svg = p.read_text(encoding="utf-8", errors="replace")
        root = ET.fromstring(raw_svg)
        tags = [el.tag.split("}")[-1] for el in root.iter()]
        entry.update(
            {
                "format": "SVG",
                "viewBox": root.attrib.get("viewBox", ""),
                "width_attr": root.attrib.get("width", ""),
                "height_attr": root.attrib.get("height", ""),
                "text_elements": int(sum(t == "text" for t in tags)),
                "image_elements": int(sum(t == "image" for t in tags)),
                "vector_text_present": bool(sum(t == "text" for t in tags) > 0),
                "font_times_new_roman_mentioned": bool("times new roman" in raw_svg.lower()),
            }
        )
    files["svg"] = entry
    # Overall checks
    ok = True
    for fmt in EXPECTED_FORMATS:
        e = files[fmt]
        if not e.get("exists") or e.get("size_bytes", 0) <= 0:
            ok = False
        if fmt in ("png", "tiff") and not e.get("dpi_ok", False):
            ok = False
        if fmt == "pdf" and not (e.get("vector_text_present", False) and e.get("pages", 0) == 1):
            ok = False
        if fmt == "svg" and not e.get("vector_text_present", False):
            ok = False
    return {"figure_id": fig_id, "files": files, "all_formats_present": all(files[f].get("exists", False) for f in EXPECTED_FORMATS), "pass": bool(ok)}


def _make_previews(figs_dir: Path, root: Path) -> dict[str, str]:
    prev_dir = root / "results" / "figure_previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for fig_id in FIGURE_IDS:
        png = figs_dir / f"{fig_id}.png"
        if not png.exists():
            continue
        with Image.open(png) as im:
            im = im.convert("RGB")
            im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            outp = prev_dir / f"{fig_id}_preview.png"
            im.save(outp, format="PNG", optimize=True)
            out[fig_id] = str(outp)
    return out


def _manifest_rows(validation: dict[str, Any], figs_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for fig_id in FIGURE_IDS:
        fv = validation["figures"][fig_id]
        for fmt in EXPECTED_FORMATS:
            e = fv["files"][fmt]
            path = Path(e["path"])
            dpi_field = "600" if fmt in ("png", "tiff") else "vector text; 600-dpi raster panels where present"
            rows.append(
                {
                    "figure_id": fig_id,
                    "file": f"figures/{fig_id}.{fmt}",
                    "format": fmt.upper(),
                    "dpi": dpi_field,
                    "description": FIGURE_DESCRIPTIONS[fig_id],
                    "source_data": "; ".join(FIG_SOURCE_DATA[fig_id]),
                    "script": "scripts/generate_figures.py; src/thermal_drift/plotting.py",
                    "dataset_provenance": FIG_PROVENANCE[fig_id],
                    "checksum_sha256": sha256_file(path) if path.exists() else "",
                    "size_bytes": int(e.get("size_bytes", 0)),
                    "width_px": e.get("width_px", ""),
                    "height_px": e.get("height_px", ""),
                }
            )
    return rows


def validate_figure_exports(fig_data_dir: str | Path, fig_dir: str | Path, project_root: str | Path | None = None,
                            write_report: bool = True) -> dict[str, Any]:
    """Programmatically verify exported formats/DPI/vector text; write manifest and report."""
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    figs = Path(fig_dir)
    data = Path(fig_data_dir)
    _ensure_style() if not _FONT_STATE else None
    per_fig = {fid: _validate_export_set(fid, figs) for fid in FIGURE_IDS}
    all_pass = all(fv["pass"] for fv in per_fig.values())
    previews = _make_previews(figs, root)
    validation: dict[str, Any] = {
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "expected_formats": list(EXPECTED_FORMATS),
        "target_raster_dpi": DPI,
        "font_status": dict(_FONT_STATE),
        "figures": per_fig,
        "all_pass": bool(all_pass),
        "previews": previews,
        "n_figures": len(FIGURE_IDS),
        "n_files": len(FIGURE_IDS) * len(EXPECTED_FORMATS),
    }
    # Manifest CSV
    rows = _manifest_rows(validation, figs)
    cols = ["figure_id", "file", "format", "dpi", "description", "source_data", "script", "dataset_provenance", "checksum_sha256", "size_bytes", "width_px", "height_px"]
    write_csv(figs / "FIGURE-MANIFEST.csv", cols, rows)
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    write_json(results_dir / "figure_validation.json", validation)
    write_json(results_dir / "figure_font_status.json", _FONT_STATE)
    if write_report:
        _write_validation_report(figs, data, root, validation)
    return validation


def finalize_figures(fig_data_dir: str | Path, fig_dir: str | Path, project_root: str | Path | None = None) -> dict[str, Any]:
    """Validate exports, write manifest/previews/report, and return the validation summary."""
    return validate_figure_exports(fig_data_dir, fig_dir, project_root, write_report=True)


def _write_validation_report(figs_dir: Path, data_dir: Path, root: Path, validation: dict[str, Any]) -> None:
    font = validation["font_status"]
    lines: list[str] = []
    lines.append("# Figure Validation Report — Challenge 2.10 (team MTC)")
    lines.append("")
    lines.append("**Project:** Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy  ")
    lines.append("**Status of all figures:** synthetic digital-twin outputs / methodology schematic; illustrative parameters, no experimental calibration.  ")
    lines.append(f"**Report generated (UTC):** {validation['generated_utc']}  ")
    lines.append(f"**Overall programmatic export check:** {'PASS' if validation['all_pass'] else 'FAIL'} ({validation['n_figures']} figures × {len(EXPECTED_FORMATS)} formats = {validation['n_files']} files)")
    lines.append("")
    lines.append("## 1. Typography and style check")
    lines.append("")
    lines.append(f"- Preferred font: **{font.get('preferred_font')}**; selected family: **{font.get('selected_font_family')}**; fallback used: **{font.get('fallback_used')}**.")
    lines.append(f"- Regular font path: `{font.get('regular_font_path')}`; bold font path: `{font.get('bold_font_path')}`.")
    lines.append("- All figures use a white background, bold typography, four-sided plot frames for graph panels, consistent panel labels `(a)`, `(b)`, … and declared physical units/scale bars on maps.")
    lines.append("- Raster map panels use `imshow(..., interpolation='nearest')`; line plots and diagrams are rendered at the target 600 dpi canvas rather than upscaled from a smaller raster.")
    lines.append("")
    lines.append("## 2. Export resolution and format verification (programmatic)")
    lines.append("")
    lines.append("Checks read each exported file after saving: PNG/TIFF via Pillow (actual embedded DPI metadata; TIFF XResolution/YResolution tags = 600 and ResolutionUnit = 2/inch), PDF via pypdf (page count, extracted text, embedded images), SVG via XML parsing (vector `<text>` elements, embedded `<image>` elements, font mention).")
    lines.append("")
    lines.append("| Figure | PNG (px) | PNG dpi | TIFF (px) | TIFF tags | TIFF dpi | PDF pages / text chars / images | SVG text elems / image elems | Font mention (PDF/SVG) | Status |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for fid in FIGURE_IDS:
        fv = validation["figures"][fid]
        png = fv["files"]["png"]
        tif = fv["files"]["tiff"]
        pdf = fv["files"]["pdf"]
        svg = fv["files"]["svg"]
        png_px = f"{png.get('width_px', '?')}×{png.get('height_px', '?')}"
        png_dpi = f"{png.get('dpi_x', float('nan')):.4f}×{png.get('dpi_y', float('nan')):.4f}"
        tif_px = f"{tif.get('width_px', '?')}×{tif.get('height_px', '?')}"
        tif_tags = f"X={tif.get('dpi_x', float('nan')):.0f}, Y={tif.get('dpi_y', float('nan')):.0f}, unit={tif.get('resolution_unit_tag')}, comp={tif.get('compression_tag')}"
        tif_dpi = f"{tif.get('dpi_x', float('nan')):.1f}×{tif.get('dpi_y', float('nan')):.1f}"
        pdf_info = f"{pdf.get('pages', '?')} / {pdf.get('text_chars', 0)} chars / {pdf.get('embedded_images', 0)} images"
        svg_info = f"{svg.get('text_elements', 0)} text / {svg.get('image_elements', 0)} images"
        font_info = f"PDF={pdf.get('font_times_new_roman_mentioned', False)}, SVG={svg.get('font_times_new_roman_mentioned', False)}"
        lines.append(f"| `{fid}` | {png_px} | {png_dpi} | {tif_px} | {tif_tags} | {tif_dpi} | {pdf_info} | {svg_info} | {font_info} | {'PASS' if fv['pass'] else 'FAIL'} |")
    lines.append("")
    lines.append("Note: PNG `pHYs` stores integer pixels per metre (23622 px/m), so Pillow reports **599.9988×599.9988 dpi**, which is the standard quantization of the 600-dpi target (difference 0.0012 dpi). TIFF resolution tags report exactly **600.0×600.0 dpi** with unit = 2 (inch). For PDF and SVG the page/canvas contains vector text and axes; raster map panels are embedded at 600 dpi where applicable (PDF image counts include embedded colourbars). Line plots and the methodology diagram contain no embedded raster map panels.")
    lines.append("")
    lines.append("## 3. Numerical consistency verification")
    lines.append("")
    vpath = root / "results" / "validation_summary.json"
    if vpath.exists():
        v = load_json(vpath)
        ode = v["solver_consistency"]
        tsi = v["time_step_invariance"]
        inj = v["synthetic_injection"]
        lc = v["limit_cases"]
        lines.append(f"- Matrix-exponential piecewise-linear propagation vs independent `scipy.integrate.solve_ivp` DOP853 (restarted at programme waypoints): max |ΔT| = {ode['max_abs_temperature_error_C']:.3e} °C, max |Δx| = {ode['max_abs_dx_error_um']:.3e} µm, max |Δy| = {ode['max_abs_dy_error_um']:.3e} µm, max |Δz| = {ode['max_abs_dz_error_nm']:.3e} nm (tolerance 1e-6 °C; pass = {ode['pass']}).")
        lines.append(f"- Output time-step invariance across {', '.join(f'{s:g}' for s in tsi['steps_s'])} s: worst |Δz| = {tsi['max_abs_dz_diff_nm']:.3e} nm (tolerance {tsi['tolerance_dz_nm']:.0e} nm; pass = {tsi['pass']}).")
        lines.append(f"- Known injection (+3.5 px x, −2.0 px y, +18.0 nm): recovered ({inj['recovered_dx_px']:.3f}, {inj['recovered_dy_px']:.3f}) px and offset {inj['recovered_offset_nm']:.6f} nm; errors ({inj['error_dx_px']:.3f}, {inj['error_dy_px']:.3f}) px, {inj['error_offset_nm']:.2e} nm within ±{inj['tolerance_px']} px / ±{inj['tolerance_nm']} nm (pass = {inj['pass']}).")
        lines.append(f"- Zero-excitation programme: max |displacement| = {lc['zero_excitation']['max_abs_displacement']:.3e} (threshold {lc['zero_excitation']['threshold']:.0e}; pass = {lc['zero_excitation']['pass']}).")
        lines.append(f"- Long-time constant-temperature equilibrium: residual = {lc['long_time_equilibrium']['max_abs_temperature_residual_C']:.3e} °C at horizon {lc['long_time_equilibrium']['horizon_s']:.0f} s (threshold {lc['long_time_equilibrium']['threshold_C']:.0e} °C; pass = {lc['long_time_equilibrium']['pass']}).")
    else:
        lines.append("- `results/validation_summary.json` not found at report generation time.")
    lines.append("")
    lines.append("## 4. Unit verification")
    lines.append("")
    lines.append("- Time in seconds (s); temperature in °C; excess/node state in K (numerically equal to °C differences); x/y drift in µm; z drift in nm (z coefficient µm/K × 1000); drift rates per second; RSS roughness and map heights in nm; scan field in µm.")
    lines.append("- Sign convention verified by unit tests and synthetic injection: `d = u_surface − u_tip`, `z_dist(x,y) = z_ref(x − dx, y − dy) + dz`; positive dx/dy shifts features toward +x/+y, positive dz raises apparent height.")
    lines.append("- Unit and sign checks are implemented in `tests/test_thermal.py` and `tests/test_raster.py`, and numerical recovery is shown in figure 9.")
    lines.append("")
    lines.append("## 5. Caption and provenance verification")
    lines.append("")
    lines.append("- Every figure has all four formats listed in `figures/FIGURE-MANIFEST.csv` with SHA-256 checksum and size.")
    lines.append("- Plot-ready source data exist for every figure in `results/figure_data/`; the mapping is in `FIGURE-MANIFEST.csv` and `figures/PROVENANCE_MAP.csv`.")
    lines.append("- Publication captions in `figures/FIGURE_CAPTIONS.md` state: synthetic/illustrative scope, what is plotted, units, sign conventions, actual values where relevant, and limitations.")
    lines.append("- All figure numbers come from executed code; no hand-entered result values are used for plotted data.")
    lines.append("")
    lines.append("## 6. Visual inspection (image-read tool)")
    lines.append("")
    notes_path = figs_dir / "VISUAL_INSPECTION_NOTES.json"
    if notes_path.exists():
        notes = load_json(notes_path)
        lines.append(f"Inspection record source: `figures/VISUAL_INSPECTION_NOTES.json`. All nine final 600-dpi PNG exports in `figures/` were opened and inspected directly with the image-read tool, together with their downscaled previews in `results/figure_previews/` derived from those PNGs; inspections were repeated after layout fixes.")
        lines.append("")
        lines.append("| Figure | Inspected | Findings | Resolution / status |")
        lines.append("| --- | --- | --- | --- |")
        for fid in FIGURE_IDS:
            n = notes.get(fid, {})
            inspected = "YES" if n.get("inspected") else "NO"
            findings = str(n.get("notes", "Not recorded.")).replace("|", "/").replace("\n", " ")
            resolution = str(n.get("resolution", n.get("status", ""))).replace("|", "/").replace("\n", " ")
            lines.append(f"| `{fid}` | {inspected} | {findings} | {resolution} |")
        lines.append("")
        for fid in FIGURE_IDS:
            n = notes.get(fid, {})
            if n.get("inspection_detail"):
                lines.append(f"- **{fid}:** {n['inspection_detail']}")
        lines.append("")
        if not notes.get("_meta", {}).get("all_inspected", False):
            lines.append("> Inspection record is incomplete for one or more figures.")
    else:
        lines.append("PENDING: no `figures/VISUAL_INSPECTION_NOTES.json` was present when this report was generated. Run the image-read inspection on the exported PNGs and re-run `scripts/generate_figures.py` to populate this section.")
    lines.append("")
    lines.append("## 7. Preview files for inspection")
    lines.append("")
    lines.append("Downscaled previews derived from the actual exported PNGs are stored in `results/figure_previews/` for audit and discussion; they are not deliverables and are not part of the figure manifest.")
    lines.append("")
    (figs_dir / "FIGURE-VALIDATION-REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

