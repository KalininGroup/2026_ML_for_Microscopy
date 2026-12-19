"""Plot styling, palette, AFM image helpers and multi-format export checks.

Mandatory figure standard (Challenge 1.12 supplementary directive)
------------------------------------------------------------------
* white background, Times New Roman Bold typography (verified, fallback only
  if the font is missing and recorded),
* four-sided frames for quantitative plots, consistent panel labels (a), (b), ...
* AFM panels use ``interpolation="nearest"`` with scale bars in physical units,
* every figure exported as PNG and TIFF at 600 DPI plus PDF and SVG,
* exports verified programmatically (Pillow DPI / format, SVG XML text &
  raster counts, PDF header & font/image objects).
"""
from __future__ import annotations

import hashlib
import io
import json
import pathlib
import re
import xml.etree.ElementTree as ET
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

EXPORT_FORMATS = ("png", "tiff", "pdf", "svg")
EXPORT_DPI = 600

FONT_PRIMARY = "Times New Roman"
FONT_FALLBACK = "DejaVu Serif"

# Consistent colour scheme (colour-blind aware, print-friendly)
COLORS: dict[str, str] = {
    "detail": "#1B7F5E",
    "noise": "#C24D2C",
    "line": "#C98A00",
    "consistency": "#6A4C93",
    "Proposed_Q": "#123E6B",
    "Rq_smoothness": "#6B6B6B",
    "SNR_Rq": "#2E86AB",
    "Laplacian_variance": "#C24D2C",
    "Brenner_gradient": "#8E6BB8",
    "Albert": "#2E6DA4",
    "Bob": "#C98A00",
    "Clara": "#1B7F5E",
    "Diana": "#6A4C93",
    "clean": "#333333",
}

SUBSCORE_LABELS = {
    "detail": "Detail",
    "noise": "Noise",
    "line": "Line/Artifact",
    "consistency": "Consistency",
}
METRIC_LABELS = {
    "Proposed_Q": "Proposed Q",
    "Rq_smoothness": "Rq (smoothness)",
    "SNR_Rq": "SNR (Rq/$\\sigma_n$)",
    "Laplacian_variance": "Laplacian var.",
    "Brenner_gradient": "Brenner gradient",
}
CORRUPTION_LABELS = {
    "noise": "Additive noise",
    "row_offsets": "Row offsets",
    "row_gain": "Row-gain stripes",
    "spikes_density": "Spikes (density)",
    "spikes_amplitude": "Spikes (amplitude)",
    "blur": "Gaussian blur",
    "shared_stripe": "Shared stripe (diagnostic)",
}
CORRUPTION_XLABELS = {
    "noise": "$\\alpha$: added $\\sigma$ per direction / Rq",
    "row_offsets": "$\\beta$: row-offset $\\sigma$ per direction / Rq",
    "row_gain": "$\\gamma$: log-gain $\\sigma$ (independent F/B)",
    "spikes_density": "Spike density (fraction of pixels)",
    "spikes_amplitude": "Spike amplitude / Rq (density $10^{-3}$)",
    "blur": "Gaussian $\\sigma$ (px; 1 px = 2 nm)",
    "shared_stripe": "$\\gamma$: log-gain $\\sigma$ (shared F=B)",
}


def font_verification() -> dict[str, Any]:
    """Resolve the actual font files matplotlib will use and record fallbacks."""
    info: dict[str, Any] = {"primary_family": FONT_PRIMARY, "formats_requested": list(EXPORT_FORMATS),
                            "dpi": EXPORT_DPI, "weights": {}}
    ok = True
    for key, weight, style in (("normal", "normal", "normal"), ("bold", "bold", "normal"),
                               ("italic", "normal", "italic")):
        try:
            path = fm.findfont(fm.FontProperties(family=FONT_PRIMARY, weight=weight, style=style),
                               fallback_to_default=False)
            info["weights"][key] = {"resolved": path, "fallback": False, "weight": weight, "style": style}
        except Exception as exc:  # pragma: no cover - only if Times New Roman missing
            ok = False
            path = fm.findfont(fm.FontProperties(family=FONT_FALLBACK, weight=weight, style=style))
            info["weights"][key] = {"resolved": path, "fallback": True, "weight": weight, "style": style,
                                    "error": str(exc)}
    info["times_new_roman_available"] = bool(ok)
    info["fallback_family"] = None if ok else FONT_FALLBACK
    return info


def setup_style() -> dict[str, Any]:
    """Apply the white academic-poster style globally and return the font report."""
    import logging

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    info = font_verification()
    family = FONT_PRIMARY if info["times_new_roman_available"] else FONT_FALLBACK
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [family, "Times", "DejaVu Serif"],
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "figure.titleweight": "bold",
        "font.size": 9.0,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#555555",
        "mathtext.fontset": "custom",
        "mathtext.rm": family + ":bold",
        "mathtext.it": family + ":italic:bold",
        "mathtext.bf": family + ":bold",
        "mathtext.sf": family + ":bold",
        "mathtext.tt": family + ":bold",
        "mathtext.cal": family + ":italic:bold",
        "mathtext.default": "regular",
        "axes.unicode_minus": False,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.minor.width": 0.7,
        "ytick.minor.width": 0.7,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "savefig.transparent": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "afm-quality-1.12",
        "image.interpolation": "nearest",
        "figure.dpi": 100,
        "savefig.dpi": EXPORT_DPI,
    })
    info["resolved_family"] = family
    return info


def style_axes(ax, grid: bool = False, box: bool = True) -> None:
    """Four-sided frame, outward ticks and explicit bold serif tick labels."""
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(box)
        ax.spines[side].set_linewidth(0.9)
        ax.spines[side].set_color("black")
    ax.tick_params(axis="both", which="major", direction="out", length=3.5, width=0.9,
                   colors="black", top=False, right=False)
    ax.tick_params(axis="both", which="minor", direction="out", length=2.0, width=0.7,
                   colors="black", top=False, right=False)
    if grid:
        ax.grid(True, color="#D9D9D9", linewidth=0.5, alpha=0.9, zorder=0)
        ax.set_axisbelow(True)
    for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        t.set_fontweight("bold")
    _bold_offset_texts(ax)


def _bold_offset_texts(ax) -> None:
    for axis in (ax.xaxis, ax.yaxis):
        try:
            off = axis.get_offset_text()
            off.set_fontweight("bold")
            off.set_fontsize(7.5)
        except Exception:
            pass


def style_colorbar(cbar) -> None:
    try:
        cbar.outline.set_linewidth(0.8)
        for t in cbar.ax.get_yticklabels():
            t.set_fontweight("bold")
            t.set_fontsize(7.0)
        cbar.set_label(cbar.ax.get_ylabel(), fontweight="bold", fontsize=7.5)
        cbar.ax.tick_params(width=0.7, length=2.5, labelsize=7.0)
    except Exception:
        pass


def panel_label(ax, label: str, x: float = -0.02, y: float = 1.015, inside: bool = False,
                color: str = "black", fontsize: float = 10.0, badge: bool = False):
    """Place a bold panel label '(a)' consistently relative to an axes."""
    kw: dict[str, Any] = {}
    if inside:
        x, y = 0.025, 0.975
        ha, va = "left", "top"
        if badge:
            kw["bbox"] = dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85)
    else:
        ha, va = "left", "bottom"
    return ax.text(x, y, label, transform=ax.transAxes, ha=ha, va=va, color=color,
                   fontsize=fontsize, fontweight="bold", zorder=20, **kw)


def plot_afm(ax, z: np.ndarray, vmin: float | None = None, vmax: float | None = None,
             cmap: str = "gray", robust: tuple[float, float] = (1.0, 99.0),
             symmetric: bool = False):
    """Show an AFM image with nearest-neighbour interpolation and fixed scaling."""
    z = np.asarray(z, dtype=np.float64)
    if vmin is None or vmax is None:
        if symmetric:
            lim = float(np.percentile(np.abs(z), max(robust[1], 90.0)))
            lim = max(lim, 1e-9)
            vmin, vmax = -lim, lim
        else:
            vmin, vmax = [float(v) for v in np.percentile(z, list(robust))]
            if vmax <= vmin:
                vmax = vmin + 1e-9
    im = ax.imshow(z, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
                   aspect="equal", origin="upper")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.8)
        s.set_color("black")
    return im


def add_scale_bar(ax, length_px: float, label: str = "200 nm", color: str = "white",
                  loc: str = "br", lw: float = 2.4, fontsize: float = 7.2,
                  pad_px: float = 9.0, bar_h_px: float = 3.0):
    """Draw a physical scale bar on an image axes in pixel data coordinates."""
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    # with origin='upper' ylim runs from n-0.5 (bottom) to -0.5 (top)
    left, right = min(xlim), max(xlim)
    top, bottom = min(ylim), max(ylim)
    if loc == "br":
        x1 = right - pad_px
        x0 = x1 - length_px
        y0 = bottom - pad_px
        rect = plt.Rectangle((x0, y0 - bar_h_px / 2), length_px, bar_h_px, facecolor=color,
                             edgecolor="black", linewidth=0.55, zorder=25)
        ax.add_patch(rect)
        txt = ax.text(0.5 * (x0 + x1), y0 - bar_h_px / 2 - 2.2, label, ha="center", va="bottom",
                      color=color, fontsize=fontsize, fontweight="bold", zorder=26)
    elif loc == "tr":
        x1 = right - pad_px
        x0 = x1 - length_px
        y0 = top + pad_px
        rect = plt.Rectangle((x0, y0 - bar_h_px / 2), length_px, bar_h_px, facecolor=color,
                             edgecolor="black", linewidth=0.55, zorder=25)
        ax.add_patch(rect)
        txt = ax.text(0.5 * (x0 + x1), y0 + bar_h_px / 2 + 2.2, label, ha="center", va="top",
                      color=color, fontsize=fontsize, fontweight="bold", zorder=26)
    else:  # bottom-left
        x0 = left + pad_px
        x1 = x0 + length_px
        y0 = bottom - pad_px
        rect = plt.Rectangle((x0, y0 - bar_h_px / 2), length_px, bar_h_px, facecolor=color,
                             edgecolor="black", linewidth=0.55, zorder=25)
        ax.add_patch(rect)
        txt = ax.text(0.5 * (x0 + x1), y0 - bar_h_px / 2 - 2.2, label, ha="center", va="bottom",
                      color=color, fontsize=fontsize, fontweight="bold", zorder=26)
    try:
        import matplotlib.patheffects as pe
        txt.set_path_effects([pe.withStroke(linewidth=1.8, foreground="black")])
    except Exception:
        pass


def text_badge(ax, text: str, xy: tuple[float, float] = (0.025, 0.025), ha: str = "left",
               va: str = "bottom", fontsize: float = 6.8, color: str = "black",
               alpha: float = 0.88):
    return ax.text(xy[0], xy[1], text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize,
                   fontweight="bold", color=color, zorder=26,
                   bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=alpha))


def save_figure_all_formats(fig, fig_id: str, figures_dir: str | pathlib.Path,
                            title: str = "", dpi: int = EXPORT_DPI) -> dict[str, Any]:
    """Save one figure as PNG, TIFF (LZW), PDF and SVG at 600 DPI; return file info."""
    fd = pathlib.Path(figures_dir)
    fd.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    plt.rcParams["svg.hashsalt"] = "afm-quality-1.12-" + fig_id
    paths = {
        "png": fd / f"{fig_id}.png",
        "tiff": fd / f"{fig_id}.tiff",
        "pdf": fd / f"{fig_id}.pdf",
        "svg": fd / f"{fig_id}.svg",
    }
    fig.savefig(paths["png"], format="png", dpi=dpi, facecolor="white", edgecolor="white")
    fig.savefig(paths["tiff"], format="tiff", dpi=dpi, facecolor="white", edgecolor="white",
                pil_kwargs={"dpi": (dpi, dpi), "compression": "tiff_lzw"})
    fig.savefig(paths["pdf"], format="pdf", dpi=dpi, facecolor="white", edgecolor="white",
                metadata={"Title": title or fig_id, "Creator": "afm_quality (Challenge 1.12)",
                          "Producer": "Matplotlib"})
    fig.savefig(paths["svg"], format="svg", dpi=dpi, facecolor="white", edgecolor="white",
                metadata={"Title": title or fig_id, "Creator": "afm_quality (Challenge 1.12)"})
    for fmt, p in paths.items():
        outputs[fmt] = str(p)
    return outputs


def sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_figure_files(fig_id: str, figures_dir: str | pathlib.Path,
                        expected_dpi: float = EXPORT_DPI) -> dict[str, Any]:
    """Programmatically inspect exported files: actual format, size, DPI, vector text."""
    fd = pathlib.Path(figures_dir)
    report: dict[str, Any] = {"figure_id": fig_id, "files": {}, "issues": []}
    paths = {
        "png": fd / f"{fig_id}.png",
        "tiff": fd / f"{fig_id}.tiff",
        "pdf": fd / f"{fig_id}.pdf",
        "svg": fd / f"{fig_id}.svg",
    }
    for fmt, p in paths.items():
        if not p.exists() or p.stat().st_size == 0:
            report["issues"].append(f"missing_or_empty:{fmt}")
            continue
        entry: dict[str, Any] = {"path": p.name, "size_bytes": int(p.stat().st_size),
                                 "sha256": sha256_file(p)}
        if fmt == "png":
            with Image.open(p) as im:
                im.load()
                dpi = im.info.get("dpi", (None, None))
                entry.update({"format": im.format, "mode": im.mode, "width_px": im.width,
                              "height_px": im.height, "dpi_x": float(dpi[0]) if dpi[0] else None,
                              "dpi_y": float(dpi[1]) if dpi[1] else None,
                              "dpi_ok": bool(dpi[0] and dpi[1] and abs(float(dpi[0]) - expected_dpi) <= 1.0
                                             and abs(float(dpi[1]) - expected_dpi) <= 1.0)})
            if not entry["dpi_ok"]:
                report["issues"].append(f"png_dpi:{entry['dpi_x']}x{entry['dpi_y']}")
            if im.format != "PNG":
                report["issues"].append("png_format_mismatch")
        elif fmt == "tiff":
            with Image.open(p) as im:
                im.load()
                dpi = im.info.get("dpi", (None, None))
                comp = im.info.get("compression", "")
                entry.update({"format": im.format, "mode": im.mode, "width_px": im.width,
                              "height_px": im.height, "compression": str(comp),
                              "dpi_x": float(dpi[0]) if dpi[0] else None,
                              "dpi_y": float(dpi[1]) if dpi[1] else None,
                              "dpi_ok": bool(dpi[0] and dpi[1] and abs(float(dpi[0]) - expected_dpi) <= 1.0
                                             and abs(float(dpi[1]) - expected_dpi) <= 1.0)})
            if not entry["dpi_ok"]:
                report["issues"].append(f"tiff_dpi:{entry['dpi_x']}x{entry['dpi_y']}")
            if im.format != "TIFF":
                report["issues"].append("tiff_format_mismatch")
        elif fmt == "pdf":
            data = p.read_bytes()
            entry["header"] = data[:8].decode("latin-1", "replace")
            entry["pages"] = len(re.findall(rb"/Type\s*/Page[^s]", data))
            entry["font_objects"] = len(re.findall(rb"/Type\s*/Font", data))
            entry["image_xobjects"] = len(re.findall(rb"/Subtype\s*/Image", data))
            entry["has_vector_text_fonts"] = entry["font_objects"] > 0
            entry["mediabox"] = [m.decode("latin-1") for m in re.findall(rb"/MediaBox\s*\[[^\]]*\]", data)[:1]]
            if not data.startswith(b"%PDF"):
                report["issues"].append("pdf_header")
            if not entry["has_vector_text_fonts"]:
                report["issues"].append("pdf_no_font_objects")
        elif fmt == "svg":
            txt = p.read_text(encoding="utf-8", errors="replace")
            try:
                root = ET.fromstring(txt.encode("utf-8"))
                ns = {"svg": "http://www.w3.org/2000/svg"}
                n_text = len(root.findall(".//svg:text", ns))
                n_image = len(root.findall(".//svg:image", ns))
                n_path = len(root.findall(".//svg:path", ns))
                entry.update({"xml_parse_ok": True, "text_elements": n_text,
                              "image_elements": n_image, "path_elements": n_path,
                              "width": root.attrib.get("width", ""),
                              "height": root.attrib.get("height", ""),
                              "viewBox": root.attrib.get("viewBox", "")})
            except Exception as exc:
                entry.update({"xml_parse_ok": False, "error": str(exc)})
                report["issues"].append("svg_xml_parse")
            entry["embedded_raster_count"] = txt.count("data:image/png;base64")
            entry["has_vector_text"] = int(entry.get("text_elements", 0)) > 0
            if not entry.get("xml_parse_ok"):
                pass
            elif not entry["has_vector_text"]:
                report["issues"].append("svg_no_text_elements")
        report["files"][fmt] = entry
    # raster dimension consistency between PNG and TIFF, and sizes across formats
    png = report["files"].get("png", {})
    tiff = report["files"].get("tiff", {})
    report["raster_dimensions_match_png_tiff"] = bool(
        png.get("width_px") == tiff.get("width_px") and png.get("height_px") == tiff.get("height_px"))
    if png and tiff and not report["raster_dimensions_match_png_tiff"]:
        report["issues"].append("png_tiff_dimension_mismatch")
    report["all_formats_present"] = all(f in report["files"] for f in EXPORT_FORMATS)
    report["passed"] = bool(report["all_formats_present"] and not report["issues"])
    return report


# --------------------------------------------------------------------------- #
# schematic helpers (pure vector shapes)
# --------------------------------------------------------------------------- #
def flow_box(ax, xy: tuple[float, float], w: float, h: float, title: str, body: str = "",
             facecolor: str = "#F2F5F9", edgecolor: str = "#123E6B", title_size: float = 8.6,
             body_size: float = 7.2, title_color: str = "#123E6B") -> None:
    """Rounded vector box with bold title and optional body text (axis coords 0-1)."""
    box = FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.006,rounding_size=0.014",
                         linewidth=1.1, edgecolor=edgecolor, facecolor=facecolor, zorder=2)
    ax.add_patch(box)
    cx = xy[0] + w / 2
    if body:
        ax.text(cx, xy[1] + h * 0.70, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold", color=title_color, zorder=3)
        ax.text(cx, xy[1] + h * 0.31, body, ha="center", va="center", fontsize=body_size,
                fontweight="bold", color="#1A1A1A", zorder=3, linespacing=1.25)
    else:
        ax.text(cx, xy[1] + h / 2, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold", color=title_color, zorder=3, linespacing=1.25)


def flow_arrow(ax, start: tuple[float, float], end: tuple[float, float],
               color: str = "#123E6B", lw: float = 1.5, rad: float = 0.0) -> None:
    arr = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, linewidth=lw,
                          color=color, zorder=1,
                          connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(arr)
