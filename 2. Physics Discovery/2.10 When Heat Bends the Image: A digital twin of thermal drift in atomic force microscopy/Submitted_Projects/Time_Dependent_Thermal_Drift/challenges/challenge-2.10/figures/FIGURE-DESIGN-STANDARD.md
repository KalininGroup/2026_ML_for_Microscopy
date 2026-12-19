# Figure Design Standard — Challenge 2.10 (team MTC)

This standard applies to all scientific figures in `figures/` and is implemented in `src/thermal_drift/plotting.py`. It was also used to verify the final exports (`figures/FIGURE-VALIDATION-REPORT.md`).

---

## 1. Scientific integrity and content rules

- Every plotted value must come from executed simulation/validation code and be stored as plot-ready CSV/JSON in `results/figure_data/` before rendering.
- Figures must never imply experimental calibration. Every caption and relevant in-figure note states **synthetic digital twin / illustrative assumed parameters / no experimental calibration**.
- The methodology diagram is drawn with matplotlib patches/text and explicitly labelled **“Methodology diagram (schematic, not data)”**; no AI-generated imagery is used.
- Negative findings and limitations are shown where relevant (e.g., time-varying phase shift vs mean applied drift, 300/600 s identical early-hold images, explicit limitations panel in Figure 9).
- Figures are distinct from application screenshots; no screenshots are included.

---

## 2. Typography and page style

| Property | Standard | Implementation / verification |
| --- | --- | --- |
| Font family | **Times New Roman Bold** wherever available | `configure_style()` calls `font_manager.findfont` for regular and bold weight. Available: `C:\Windows\Fonts\times.ttf`, `C:\Windows\Fonts\timesbd.ttf`; fallback `DejaVu Serif` not triggered. Recorded in `results/figure_font_status.json` and report §1. |
| Weight | Bold for titles, axis labels, tick labels, legends, colorbar labels, panel labels, annotations, map scale-bar labels | Global `font.weight=bold`, `axes.labelweight=bold`, `axes.titleweight=bold`; explicit `_bold_text()` for ticks/legends/colorbars; math via STIX with bold default |
| Math / scientific notation | STIX math, bold default; ×10ⁿ or e-notation consistently; minus signs as proper unicode minus in labels, CSV ASCII hyphen | `mathtext.fontset=stix`, `mathtext.default=bf` |
| Background | White figure and axes background; no dark theme | `figure.facecolor/axes.facecolor/savefig.facecolor = white`; colormaps on maps are data, not background |
| Base sizes | Axis labels ~9.4–10 pt; ticks 8.3–8.8 pt; legends 7.2–8.2 pt; annotations ≥6.9 pt; panel labels 12.5 pt at 600 dpi | Readable at physical figure sizes 7.5–13.2 in wide |
| Panel labels | Consistent `(a)`, `(b)`, `(c)`, … bold, placed outside/above upper-left of each panel | `_panel_label()`; panels verified by inspection |
| Four-sided frames | All graph panels show all four spines, ticks inward on all sides where appropriate | `_finish_axes()`; spines black 0.9 pt; minor ticks disabled unless used |
| Grid | Light dashed grey grid only where it aids line reading; map panels no grid | `COLORS["grid"] = #BFBFBF`, alpha 0.55 |
| Legends | Framed white/near-white box, thin grey edge, bold text; placed to avoid data (moved above axes or to margins where needed) | Verified by image inspection; no legend overlaps data labels in final exports |

---

## 3. Colour scheme (consistent and meaningful)

| Role | Hex | Used in |
| --- | --- | --- |
| Programmed temperature | `#1A1A1A` dashed | Figs 2, 3, 7, 8 |
| Stage / heater node | `#D55E00` (vermillion) | Figs 2, 3, 7, 8, 9a |
| Sample + holder node | `#0072B2` (blue) | Figs 2, 3, 7, 8, 9a |
| Scanner / cantilever env. | `#7B3294` (purple) | Figs 2, 3, 7, 8, 9a |
| Ambient enclosure | `#009E73` (bluish green) | Figs 2, 3, 7, 8, 9a |
| x drift | `#0072B2` blue | Figs 4, 7, 8 |
| y drift | `#D55E00` orange | Figs 4, 7, 8 |
| z drift | `#6A3D9A` purple | Figs 4, 7, 8 |
| Sensors S1–S4 | `#D55E00`, `#0072B2`, `#009E73`, `#CC79A7` | Fig 3 |
| Hold shading | `#E6E6E6` grey alpha 0.7 | Figs 2–4, 7, 8 |
| Scan-window shading | `#D6EAF8` light blue | Figs 2, 4, 6c, 7, 8 |
| Heating rates 1.5 / 3.0 / 6.0 | `#1B9E77`, `#D95F02`, `#7570B3` | Fig 6 |
| Hold durations 60/180/300/600 s | `#D95F02`, `#E6AB02`, `#1B9E77`, `#7570B3` | Fig 6 |
| Topography maps | `afmhot`, interpolation `nearest` | Figs 5, 7, 9b |
| Difference maps | `RdBu_r`, symmetric robust limits | Figs 5c, 7f |
| Validation pass bars | `#1B9E77`; tolerance shading/line `#C0392B` | Fig 9c |

Color choices are colorblind-friendly for categorical line series and consistent across figures (same physical node/axis always has the same color).

---

## 4. Scientific notation, units, scale bars and maps

- Physical units appear on every axis/colorbar: time (s), temperature (°C), excess (K), displacement (µm or nm), drift rate (nm/s or per s as labelled), image height (nm), spatial coordinates (µm), RMSE (nm), shift (px or µm as labelled). Image-pixel coordinates use `x (µm)` and `y (µm)`.
- No unit-less physical axis. Percentages are explicitly labelled `%`.
- Scale bars are present on all full and zoom map panels and on the injection-recovery map (1 µm full maps, 0.4 µm zoom/injection panels), with a dark under-stroke and bright bar for visibility on any colormap value.
- Map panels use `imshow(..., origin='lower', interpolation='nearest', aspect='equal')` and display `x`/`y` coordinates; shared colour scales are stated in titles/captions:
  - Fig 5 (a),(b) identical full-scale limits; (d),(e),(f) identical zoom limits; difference map uses symmetric robust limits (0.2–99.8th percentile of |difference|).
  - Fig 7 (d),(e) identical full-scale limits; (f) symmetric robust difference limits.
- Map axes tick label formatting: standard decimals are acceptable for map coordinates; line-plot axes use consistent tick formatting and scientific notation for very small errors (log axes in Fig 9a, 9c).
- Sign conventions are printed in captions and relevant footers: `d = u_surface − u_tip`, positive dx/dy shifts apparent features toward +x/+y, positive dz raises topography.

---

## 5. Figure sizes, rendering and export

- Canvas sizes (inches) are chosen for readability at physical size:
  - Fig 1: 13.2 × 7.0; Fig 2: 8.0 × 7.6; Fig 3: 8.0 × 7.5; Fig 4: 7.8 × 9.2; Fig 5: 12.2 × 9.0; Fig 6: 12.2 × 8.5; Fig 7: 12.4 × 8.7; Fig 8: 13.2 × 4.7; Fig 9: 12.2 × 8.6.
- All figures are rendered directly at **600 dpi** (`DPI = 600`) with `bbox_inches='tight'`, `pad_inches=0.07`, white facecolor. Nothing is upscaled from a low-resolution bitmap; line plots and diagrams are vector-rendered in PDF/SVG, and raster map panels are embedded at 600 dpi in PDF/SVG where present.
- **Formats exported for every figure:**
  1. PNG, 600-dpi export target (Pillow reads `dpi=(599.9988, 599.9988)` because PNG `pHYs` stores integer 23622 px/m; quantization difference 0.0012 dpi; within ±0.5 dpi tolerance).
  2. TIFF, 600 dpi, LZW compression (Pillow-verified XResolution/YResolution = 600.0, ResolutionUnit = 2/inch, Compression tag 5).
  3. PDF, TrueType embedding (`pdf.fonttype=42`), vector text/axes, embedded 600-dpi raster map panels where applicable (pypdf-verified 1 page, extractable text, font mention, image count).
  4. SVG, `svg.fonttype='none'` so text remains vector `<text>` elements with `Times New Roman` font-family declarations; embedded `<image>` for map panels only (XML-verified counts).
- File naming: `figures/<figure_id>.{png,tiff,pdf,svg}` with stable IDs `fig01_methodology_diagram` … `fig09_model_validation_and_limitations`.
- Export verification is mandatory after every rendering: `scripts/validate_figures.py` (or `finalize_figures()`), writing `figures/FIGURE-MANIFEST.csv`, `results/figure_validation.json`, `results/figure_previews/` and `figures/FIGURE-VALIDATION-REPORT.md`.

---

## 6. Review and correction workflow

1. Run full pipeline (`run.py --all`) or `scripts/generate_figures.py`.
2. Open each rendered preview/PNG with the image-read tool and inspect: typography, panel labels, four-sided frames, units, legends, annotations, overlaps, clipping, scale bars, colors, and scientific content.
3. Record issues and resolutions in `figures/VISUAL_INSPECTION_NOTES.json` (`inspected`, `notes`, `resolution`, `inspection_detail`, `_meta.all_inspected`).
4. Fix layout/code issues, re-render, re-inspect, and re-run `scripts/validate_figures.py` so the report incorporates the inspection record.
5. Only claim 600 dpi / vector compatibility from the actual programmatic checks and visual inspection recorded in the report—never by assumption.

The actual first-pass issues and final clean status are documented in `figures/FIGURE-VALIDATION-REPORT.md` §6.
