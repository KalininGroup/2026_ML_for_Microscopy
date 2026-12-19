"""Tests for figure style, export formats, DPI and verification helpers."""
from __future__ import annotations

import numpy as np
import pytest

from afm_quality.plotting import (EXPORT_DPI, EXPORT_FORMATS, add_scale_bar, font_verification,
                                  plot_afm, save_figure_all_formats, setup_style, style_axes,
                                  verify_figure_files)


def test_font_verification_and_style_setup():
    info = setup_style()
    assert info["dpi"] == 600
    assert set(info["formats_requested"]) == {"png", "tiff", "pdf", "svg"}
    # On this machine Times New Roman is installed (regular + bold verified from font files).
    if info["times_new_roman_available"]:
        assert "times" in info["weights"]["bold"]["resolved"].lower()
        assert "times" in info["weights"]["normal"]["resolved"].lower()
        assert info["resolved_family"] == "Times New Roman"
    else:  # pragma: no cover - fallback path only when the font is missing
        assert info["fallback_family"] == "DejaVu Serif"


def test_export_all_formats_and_verification(tmp_path):
    import matplotlib.pyplot as plt

    setup_style()
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    rng = np.random.default_rng(0)
    z = rng.normal(size=(64, 64))
    im = plot_afm(ax, z, cmap="gray")
    add_scale_bar(ax, 20, "40 nm")
    style_axes(ax)
    ax.set_title("(a) Synthetic test panel", loc="left")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Height (nm)")
    out = save_figure_all_formats(fig, "unit_test_figure", tmp_path, "Unit test figure")
    plt.close(fig)
    assert set(out) == set(EXPORT_FORMATS)
    rep = verify_figure_files("unit_test_figure", tmp_path)
    assert rep["passed"], rep["issues"]
    assert rep["all_formats_present"] and rep["raster_dimensions_match_png_tiff"]
    png = rep["files"]["png"]
    tif = rep["files"]["tiff"]
    assert png["format"] == "PNG" and tif["format"] == "TIFF"
    assert png["dpi_ok"] and tif["dpi_ok"]
    assert abs(png["dpi_x"] - EXPORT_DPI) <= 1.0
    assert png["width_px"] == round(4.0 * EXPORT_DPI) and png["height_px"] == round(3.0 * EXPORT_DPI)
    assert "tiff_lzw" in tif["compression"].lower() or "lzw" in tif["compression"].lower()
    pdf = rep["files"]["pdf"]
    assert pdf["header"].startswith("%PDF") and pdf["has_vector_text_fonts"]
    assert pdf["image_xobjects"] >= 1  # imshow panel is embedded raster; text is vector
    svg = rep["files"]["svg"]
    assert svg["xml_parse_ok"] and svg["has_vector_text"]
    assert svg["image_elements"] >= 1


def test_pure_vector_svg_has_no_raster(tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    setup_style()
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    ax.add_patch(Rectangle((0.1, 0.1), 0.5, 0.4, facecolor="#EEF3F8", edgecolor="#123E6B"))
    ax.text(0.5, 0.7, "Vector schematic box", ha="center", va="center", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    save_figure_all_formats(fig, "unit_vector_figure", tmp_path, "Vector test")
    plt.close(fig)
    rep = verify_figure_files("unit_vector_figure", tmp_path)
    assert rep["passed"], rep["issues"]
    svg = rep["files"]["svg"]
    assert svg["image_elements"] == 0 and svg["embedded_raster_count"] == 0
    assert svg["text_elements"] > 0
    assert rep["files"]["pdf"]["image_xobjects"] == 0


def test_verify_detects_missing_or_broken_files(tmp_path):
    rep = verify_figure_files("does_not_exist", tmp_path)
    assert not rep["passed"] and not rep["all_formats_present"]
    assert any(i.startswith("missing_or_empty") for i in rep["issues"])
    # corrupt an SVG: verification must not claim success silently
    setup_style()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(2.0, 1.5))
    ax.plot([0, 1], [0, 1])
    ax.set_title("x")
    save_figure_all_formats(fig, "unit_broken", tmp_path, "Broken")
    plt.close(fig)
    (tmp_path / "unit_broken.svg").write_text("<not-xml", encoding="utf-8")
    rep2 = verify_figure_files("unit_broken", tmp_path)
    assert not rep2["passed"] and "svg_xml_parse" in rep2["issues"]
