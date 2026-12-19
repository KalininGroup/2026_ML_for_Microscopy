# Figure validation report — Challenge 1.14

**Validation performed:** 2026-12-17 (ICT), after the final figure regeneration. **Result: all automated checks passed (6/6 figures × 9 checks); all six final PNGs were opened and visually inspected; numeric source-data checks passed with 0.0 maximum discrepancy.** Machine-readable report: `../results/figure_validation.json`; artifact manifest: `FIGURE-MANIFEST.csv` (24 artifacts: 6 figures × 4 formats).

## 1. Font, background and layout check
- Requested font resolved to `C:\Windows\Fonts\timesbd.ttf` = Times New Roman Bold (`../results/figure_font_check.json`); matplotlib emitted one fallback notice only for an unused STIX math sizing glyph (`STIXSizeFiveSym`); all visible text rendered in Times New Roman Bold.
- White background: figure/axes/savefig facecolors white; PNG corner pixels are RGB ≥250 on all four corners for all six figures.
- Four-sided frames/ticks on all data axes; panel labels (a)…(f) present; legends/annotations inside axes or figure legend area; no clipping detected in final visual inspection.

## 2. Export format verification (actual files)
| Figure | PNG (px) | PNG dpi | TIFF (px) | TIFF dpi / compression | SVG `<text>` / `<image>` / `<path>` | PDF pages / embedded font / raster |
|---|---|---:|---|---|---|---|
| Fig01_methodology | 7,963 × 4,552 | 599.999 | 7,963 × 4,552 | 600.0 / tiff_lzw | 58 / 0 / 20 | 1 / TimesNewRomanPS-BoldMT subset / none |
| Fig02_force_curves | 9,020 × 5,604 | 599.999 | 9,020 × 5,604 | 600.0 / tiff_lzw | 94 / 0 / 91 | 1 / TimesNewRomanPS-BoldMT subset / none |
| Fig03_error_vs_fraction | 7,335 × 3,117 | 599.999 | 7,335 × 3,117 | 600.0 / tiff_lzw | 25 / 0 / 75 | 1 / TimesNewRomanPS-BoldMT subset / none |
| Fig04_measurement_accuracy | 9,048 × 5,827 | 599.999 | 9,048 × 5,827 | 600.0 / tiff_lzw | 95 / 0 / 160 | 1 / TimesNewRomanPS-BoldMT subset / none |
| Fig05_baseline_comparison | 8,059 × 5,761 | 599.999 | 8,059 × 5,761 | 600.0 / tiff_lzw | 75 / 0 / 82 | 1 / TimesNewRomanPS-BoldMT subset / none |
| Fig06_failure_cases | 8,536 × 5,420 | 599.999 | 8,536 × 5,420 | 600.0 / tiff_lzw | 87 / 0 / 56 | 1 / TimesNewRomanPS-BoldMT subset / none |

- PNG DPI stored as 599.9988 (Pillow representation of 600 dpi; within 0.2 of 600) and TIFF as 600.0; PNG and TIFF dimensions identical per figure.
- PDF: each contains exactly one embedded Type42 subset of Times New Roman Bold; raw PDF stream contains no `/Subtype /Image` (all vector).
- SVG: XML parses; contains vector `<text>` and `<path>` elements, zero `<image>` raster elements, and Times New Roman font references.

## 3. Numerical consistency verification (`scripts/validate_figures.py`)
- Fig. 3 source CSV vs `results/summary_method.csv`: 32 rows; max abs diff in `rmse_mean` = **0.0** (consistent).
- Fig. 4 measurement CSV vs summary_method: max abs diff `peak_mae_mean` = **0.0**, `adh_mae_mean` = **0.0** (consistent).
- Fig. 4 parity CSVs: 4,096 rows each; recomputed from plotted data: peak MAE **0.0510009 nN**, r = **0.974658**; adhesion MAE **0.0399724 nN**, r = **0.960759** (matches figure annotations 0.051 / 0.9747 and 0.040 / 0.9608).
- Fig. 5 bars CSV vs summary_method: max abs diff = **0.0** (consistent across RMSE, peak MAE, adhesion MAE).
- Fig. 2 source CSV: 4,980 rows, all finite; panels a–f; methods original/linear/pchip/cubic/pca present.
- Fig. 6 source CSV: 1,690 rows across panels a–d, all metrics finite; each panel has ≥150 curve points (612/300/166 samples as appropriate); values match `results/failure_cases.csv` selection and `failure_curves.npz`.
- Fig. 1 is a schematic with no data series (clearly labelled in-image and in captions).

## 4. Visual inspection (actual rendered PNGs opened and checked)
| Figure | Inspection result | Corrections made during inspection |
|---|---|---|
| Fig. 1 | All six panels readable; boxes/arrows clean; no clipped text; bottom of boxes has cosmetic whitespace | None needed |
| Fig. 2 | Curves, retained-sample dots, legend, and per-panel RMSE boxes readable; no overlap with data; six panels consistent | Corrected invalid dashed line-style specification before final render |
| Fig. 3 | Lines/markers/error bars/log axes readable; note text clear | First version had the "100% retained" note overlapping lines at 50% / in importance panel; moved to top-left (uniform) and bottom-right (importance) and re-inspected |
| Fig. 4 | 2×3 panels readable; parity scatters along 1:1; annotation boxes clear; top-row x tick labels present (verified in crop) | None needed after fixing correlation column names |
| Fig. 5 | Log-scale bars readable; values printed; filled vs hatched mask legend clear | None needed |
| Fig. 6 | Four distinct failure curves readable with actual error annotations; legend/box placement clear | Replaced repeated same-pixel cases with four distinct worst-case rows for a-b-c-d and re-inspected |

## 5. Caption and provenance verification
- Captions `CAPTIONS.md` checked against source CSVs and result tables: panel labels, file/direction/fold/pixel IDs, fractions, units (nN, %, µs) and numeric annotations match the actual selected worst rows and pooled values.
- Provenance: every figure maps to script `src/force_recon/figures.py`, source CSV(s) under `figures/source_data/`, and input files F01–F09 recorded with SHA-256 in `results/eval_metadata.json`. Fig. 1 is schematic-only.
- Remaining limitation: visual inspection is a human/agent visual check of rendered PNGs, not a formal color-blindness or print-proof certification; raw dataset redistribution permission remains unresolved (figures kept local for user review).
