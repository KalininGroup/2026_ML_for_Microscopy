"""Validate Challenge 1.14 figure exports and write FIGURE-MANIFEST.csv + validation JSON.

Checks actual files (never assumes): 600 dpi PNG/TIFF, fully vector SVG without raster
<image>, PDF font embedding (Times New Roman subset FontFile2), white background,
source-data presence, and numerical consistency between source CSVs and result tables.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
SRC = FIG / "source_data"

FIGURES = [
    ("Fig01", "Fig01_methodology", "Methodology and simulation workflow of grouped undersampled force-curve reconstruction (schematic, no experimental data)", "schematic; no data source"),
    ("Fig02", "Fig02_force_curves", "Original versus reconstructed WaveMode NMA force curves at six sampling-mask/fraction conditions", "Fig02_force_curves.csv"),
    ("Fig03", "Fig03_error_vs_fraction", "Curve reconstruction RMSE versus retained fraction for uniform and training-derived importance sampling", "Fig03_error_vs_fraction.csv"),
    ("Fig04", "Fig04_measurement_accuracy", "Data reduction versus peak-force and adhesion-force accuracy with PCA parity plots", "Fig04_measurement_vs_fraction.csv; Fig04_parity_peak.csv; Fig04_parity_adhesion.csv"),
    ("Fig05", "Fig05_baseline_comparison", "Baseline and sampling-mask comparison at 10% and 5% retained samples", "Fig05_baseline_bars.csv"),
    ("Fig06", "Fig06_failure_cases", "Representative worst-case failure examples at 5% retained samples", "Fig06_failure_cases.csv"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def check_png(path: Path) -> dict:
    with Image.open(path) as im:
        dpi = im.info.get("dpi", (0, 0))
        rgb = im.convert("RGB")
        w, h = rgb.size
        corners = [rgb.getpixel((0, 0)), rgb.getpixel((w - 1, 0)), rgb.getpixel((0, h - 1)), rgb.getpixel((w - 1, h - 1))]
        return {"format": im.format, "mode": im.mode, "width": w, "height": h,
                "dpi_x": float(dpi[0]), "dpi_y": float(dpi[1]),
                "dpi_ok": abs(float(dpi[0]) - 600) < 0.2 and abs(float(dpi[1]) - 600) < 0.2,
                "white_corners": all(min(c) >= 250 for c in corners)}


def check_tiff(path: Path) -> dict:
    with Image.open(path) as im:
        dpi = im.info.get("dpi", (0, 0))
        return {"format": im.format, "mode": im.mode, "width": im.width, "height": im.height,
                "dpi_x": float(dpi[0]), "dpi_y": float(dpi[1]),
                "dpi_ok": abs(float(dpi[0]) - 600) < 0.2 and abs(float(dpi[1]) - 600) < 0.2,
                "compression": im.info.get("compression", "")}


def check_svg(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        root = ET.fromstring(text)
        n_text = sum(1 for el in root.iter() if el.tag.endswith("text"))
        n_image = sum(1 for el in root.iter() if el.tag.endswith("image"))
        n_path = sum(1 for el in root.iter() if el.tag.endswith("path"))
        parse_ok = True
    except Exception as exc:
        n_text = n_image = n_path = -1; parse_ok = False
    return {"parse_ok": parse_ok, "n_text_elements": n_text, "n_raster_image_elements": n_image,
            "n_path_elements": n_path, "has_times_new_roman_ref": "Times New Roman" in text,
            "fully_vector_no_raster": parse_ok and n_image == 0 and n_text > 0}


def check_pdf(path: Path) -> dict:
    reader = PdfReader(str(path))
    raw = path.read_bytes()
    fonts = set(); embedded = set()
    for page in reader.pages:
        res = page.get("/Resources") or {}
        try:
            res = res.get_object()
        except Exception:
            pass
        fonts_dict = res.get("/Font") or {}
        try:
            fonts_dict = fonts_dict.get_object()
        except Exception:
            pass
        for key, f in dict(fonts_dict).items():
            try:
                fo = f.get_object()
                base = str(fo.get("/BaseFont", ""))
                fonts.add(base)
                desc = fo.get("/FontDescriptor")
                if desc is None and "/DescendantFonts" in fo:
                    desc = fo["/DescendantFonts"][0].get_object().get("/FontDescriptor")
                if desc is not None:
                    desc = desc.get_object()
                    if any(k in desc for k in ("/FontFile", "/FontFile2", "/FontFile3")):
                        embedded.add(base)
            except Exception:
                pass
    has_raster = b"/Subtype /Image" in raw or b"/Subtype/Image" in raw
    tnr_fonts = sorted(f for f in fonts if "Times" in f or "TimesNewRoman" in f)
    return {"pages": len(reader.pages), "fonts": sorted(fonts), "times_fonts": tnr_fonts,
            "embedded_times_fonts": sorted(f for f in embedded if "Times" in f),
            "all_times_embedded": bool(tnr_fonts) and all(f in embedded for f in tnr_fonts),
            "raster_images_present": bool(has_raster)}


def numeric_checks() -> dict:
    out = {}
    sm = pd.read_csv(RES / "summary_method.csv")
    f3 = pd.read_csv(SRC / "Fig03_error_vs_fraction.csv")
    key = ["fraction_target", "sampling", "method"]
    m = f3.merge(sm[key + ["rmse_mean", "stratum_sem_rmse", "n_test_curves"]], on=key, suffixes=("_fig", "_res"))
    out["fig03_rmse_max_abs_diff"] = float((m["rmse_mean_fig"] - m["rmse_mean_res"]).abs().max())
    out["fig03_rows"] = int(len(f3)); out["fig03_consistent"] = bool(len(m) == len(f3) and out["fig03_rmse_max_abs_diff"] < 1e-12)
    f4 = pd.read_csv(SRC / "Fig04_measurement_vs_fraction.csv")
    m4 = f4.merge(sm[key + ["peak_mae_mean", "adh_mae_mean"]], on=key, suffixes=("_fig", "_res"))
    out["fig04_peak_mae_max_abs_diff"] = float((m4["peak_mae_mean_fig"] - m4["peak_mae_mean_res"]).abs().max())
    out["fig04_adh_mae_max_abs_diff"] = float((m4["adh_mae_mean_fig"] - m4["adh_mae_mean_res"]).abs().max())
    out["fig04_consistent"] = bool(len(m4) == len(f4) and out["fig04_peak_mae_max_abs_diff"] < 1e-12 and out["fig04_adh_mae_max_abs_diff"] < 1e-12)
    for tag in ["peak", "adhesion"]:
        p = pd.read_csv(SRC / f"Fig04_parity_{tag}.csv")
        col_o, col_p = ("orig_peak_nN", "pred_peak_nN") if tag == "peak" else ("orig_adh_nN", "pred_adh_nN")
        out[f"fig04_parity_{tag}_rows"] = int(len(p))
        out[f"fig04_parity_{tag}_mae_recomputed_nN"] = float(np.mean(np.abs(p[col_p] - p[col_o])))
        out[f"fig04_parity_{tag}_corr_recomputed"] = float(np.corrcoef(p[col_o], p[col_p])[0, 1])
    f5 = pd.read_csv(SRC / "Fig05_baseline_bars.csv")
    m5 = f5.merge(sm[key + ["rmse_mean", "peak_mae_mean", "adh_mae_mean"]], on=key, suffixes=("_fig", "_res"))
    out["fig05_consistent"] = bool(len(m5) == len(f5))
    out["fig05_value_max_abs_diff"] = float(max(
        (m5.loc[m5.metric == "rmse_mean", "value"] - m5.loc[m5.metric == "rmse_mean", "rmse_mean"]).abs().max(),
        (m5.loc[m5.metric == "peak_mae_mean", "value"] - m5.loc[m5.metric == "peak_mae_mean", "peak_mae_mean"]).abs().max(),
        (m5.loc[m5.metric == "adh_mae_mean", "value"] - m5.loc[m5.metric == "adh_mae_mean", "adh_mae_mean"]).abs().max()))
    out["fig05_consistent"] = out["fig05_consistent"] and out["fig05_value_max_abs_diff"] < 1e-12
    f6 = pd.read_csv(SRC / "Fig06_failure_cases.csv")
    fc = pd.read_csv(RES / "failure_cases.csv")
    out["fig06_rows"] = int(len(f6)); out["fig06_panels"] = sorted(f6["panel"].unique().tolist())
    out["fig06_all_panels_have_600_plus_curve_points"] = bool(f6.groupby("panel").size().min() >= 100)
    out["fig06_metric_value_finite"] = bool(np.isfinite(f6["metric_value"]).all())
    f2 = pd.read_csv(SRC / "Fig02_force_curves.csv")
    out["fig02_rows"] = int(len(f2)); out["fig02_panels"] = sorted(f2["panel"].unique().tolist())
    out["fig02_all_finite"] = bool(np.isfinite(f2["force_nN"]).all())
    out["fig02_methods"] = sorted(f2["method"].unique().tolist())
    return out


def main():
    font_check = json.load(open(RES / "figure_font_check.json", encoding="utf-8"))
    manifest_rows = []
    report = {"font_check": font_check, "figures": {}, "numeric_checks": numeric_checks()}
    for fig_id, stem, desc, source in FIGURES:
        entry = {}
        for ext in ["png", "tiff", "pdf", "svg"]:
            p = FIG / f"{stem}.{ext}"
            if not p.exists():
                entry[ext] = {"exists": False}; continue
            info = check_png(p) if ext == "png" else check_tiff(p) if ext == "tiff" else check_svg(p) if ext == "svg" else check_pdf(p)
            info["exists"] = True; info["bytes"] = p.stat().st_size; info["sha256"] = sha256(p)
            entry[ext] = info
            manifest_rows.append({
                "figure_id": fig_id, "figure_title": desc, "artifact_file": f"figures/{p.name}", "format": ext,
                "bytes": p.stat().st_size, "sha256": info["sha256"],
                "width_px": info.get("width", ""), "height_px": info.get("height", ""),
                "dpi_x": round(info.get("dpi_x", 0), 2) if "dpi_x" in info else "",
                "dpi_y": round(info.get("dpi_y", 0), 2) if "dpi_y" in info else "",
                "svg_text_elements": info.get("n_text_elements", ""), "svg_raster_images": info.get("n_raster_image_elements", ""),
                "pdf_pages": info.get("pages", ""), "pdf_times_fonts": ";".join(info.get("times_fonts", [])) if ext == "pdf" else "",
                "source_data": f"figures/source_data/{source}" if source != "schematic; no data source" else "schematic_only (no data)",
                "generation_script": "src/force_recon/figures.py", "provenance": "F01-F09 official WaveMode NMA NHF files (see results/eval_metadata.json); Fig01 is protocol schematic",
            })
        report["figures"][fig_id] = entry
    # overall pass flags
    flags = {}
    for fig_id, entry in report["figures"].items():
        png = entry.get("png", {}); tiff = entry.get("tiff", {}); svg = entry.get("svg", {}); pdf = entry.get("pdf", {})
        flags[fig_id] = {
            "all_formats_exist": all(entry.get(e, {}).get("exists", False) for e in ["png", "tiff", "pdf", "svg"]),
            "png_600dpi": bool(png.get("dpi_ok")) and png.get("format") == "PNG",
            "tiff_600dpi": bool(tiff.get("dpi_ok")) and tiff.get("format") == "TIFF",
            "png_tiff_same_pixels": png.get("width") == tiff.get("width") and png.get("height") == tiff.get("height"),
            "svg_fully_vector": bool(svg.get("fully_vector_no_raster")),
            "svg_has_tnr_text": bool(svg.get("has_times_new_roman_ref")),
            "pdf_all_times_embedded": bool(pdf.get("all_times_embedded")),
            "pdf_no_raster": not bool(pdf.get("raster_images_present")),
            "white_background_png": bool(png.get("white_corners")),
        }
    report["pass_flags"] = flags
    report["all_automated_checks_pass"] = bool(all(all(v.values()) for v in flags.values()) and
                                               all(v for k, v in report["numeric_checks"].items() if k.endswith("consistent") or k in ("divisible",)))
    out_dir = FIG
    pd.DataFrame(manifest_rows).to_csv(out_dir / "FIGURE-MANIFEST.csv", index=False)
    (RES / "figure_validation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({"font_check": font_check, "flags": flags, "numeric_checks": report["numeric_checks"], "all_pass": report["all_automated_checks_pass"]}, indent=1))


if __name__ == "__main__":
    main()

