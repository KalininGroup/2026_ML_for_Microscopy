# Figure Design Standard — Challenge 1.12

Applied to every figure in this directory through `src/afm_quality/plotting.py` (`setup_style`, `style_axes`, `plot_afm`,
`add_scale_bar`, `save_figure_all_formats`, `verify_figure_files`) and `src/afm_quality/figures.py`.

## Typography and layout

- **Background:** pure white (`figure.facecolor`, `savefig.facecolor`), no transparency.
- **Typography:** serif **Times New Roman**, weight **Bold** for all titles, axis labels, tick labels, legends, annotations and
  inline math (`mathtext.rm = Times New Roman:bold`, `mathtext.it = Times New Roman:italic:bold`). Font files are resolved and
  recorded at generation time in `font_verification.json` (here: `C:\Windows\Fonts\times.ttf`, `timesbd.ttf`, `timesi.ttf`; no
  fallback used). If Times New Roman were missing, the code falls back to DejaVu Serif and records `fallback: true` — that path was
  not triggered on this machine.
- **Sizes:** figures 9.4–10.2 inches wide, exported at **600 DPI** (5,520–6,120 px wide). Base font sizes 7–10 pt, legible at
  100 % print size.
- **Frames and ticks:** quantitative axes have four-sided frames (spines 0.9 pt), outward major/minor ticks on bottom/left, grids
  light grey (`#D9D9D9`), bold tick labels. Image panels have thin black frames and no ticks. Colorbar outlines 0.8 pt.
- **Panel labels:** lower-case letters `(a)`, `(b)`, … placed at the top-left of each panel, either as the prefix of the
  left-aligned bold title (quantitative and case panels) or as a small white rounded badge inside image panels (Figure 1).
- **No overlap/clipping:** layouts use explicit GridSpec margins and spacing; visually inspected after rendering
  (see `configs/visual_inspection.json` and `FIGURE-VALIDATION-REPORT.md` §5).

## Colour scheme (consistent across figures)

| Quantity | Colour (hex) |
|---|---|
| Detail sub-score | teal `#1B7F5E` |
| Noise sub-score | vermilion `#C24D2C` |
| Line/Artifact sub-score | amber `#C98A00` |
| Consistency sub-score | purple `#6A4C93` |
| Proposed Q | navy `#123E6B` |
| Roughness baseline (Rq) | grey `#6B6B6B` |
| SNR baseline | blue `#2E86AB` |
| Laplacian variance baseline | vermilion `#C24D2C` |
| Brenner gradient baseline | lilac `#8E6BB8` |
| Sessions | Albert `#2E6DA4`, Bob `#C98A00`, Clara `#1B7F5E`, Diana `#6A4C93` |

Height images use neutral grayscale (low = black, high = white); half-difference/residual images use the diverging `RdBu_r`
colormap centred at zero; heatmaps use sequential `Blues` where darker = stronger penalty/correct response, with wrong-direction
values annotated in red; blur-strength scatter uses `viridis`. Colour choices are colour-blind-aware, print-friendly and never
encode the same quantity with different colours in different figures.

## AFM image panels and physical units

- `interpolation='nearest'`, aspect equal, no smoothing of displayed pixels.
- **Scale bars:** 100 px = **200 nm** on all 500 × 500 px panels (1 µm scan range from NHF `rect_axis_range = [1e-6, 1e-6]` m →
  2 nm/px). Scale bars are drawn in pixel data coordinates with a black outline and white label; located bottom-right except where a
  text box occupies that corner (then top-right).
- **Colour bars:** labelled with quantity and unit (`Height (nm)`, `Height, T = (F+B)/2 (nm)`), documented as shared or per-panel
  display ranges (robust 1st–99th percentiles of the clean scan unless stated symmetric for half-differences).
- **Provenance:** every image is generated from actual NHF data (real scan or deterministic corruption with stored seed) via
  `afm_quality.corruptions.corrupt_pair`; no AI-generated microscopy images. Figure 2 is a vector schematic and is explicitly
  labelled as "not microscopy data".

## Export formats and verification

- Every figure is saved as **PNG** (600 DPI), **TIFF** (LZW lossless, 600 DPI metadata), **PDF** (600 DPI raster for image panels,
  TrueType embedded vector text, `pdf.fonttype=42`) and **SVG** (`svg.fonttype='none'`: text as `<text>` elements; image panels as
  embedded PNG `<image>` elements).
- Figure 2 (schematic) is pure vector: **0 raster `<image>` elements** in SVG and **0 image XObjects** in PDF.
- Verification is programmatic (`verify_figure_files`): re-opens every file with Pillow, parses SVG XML, inspects PDF objects,
  compares PNG/TIFF dimensions, records `dpi_x`, `dpi_y`, compression, text/image element counts and flags any issue. PNG stores
  pixels per metre, so 600 DPI reads back as 599.9988 DPI (within 0.01 of nominal); TIFF reports 600.00.
- Source data behind every figure are saved as plot-ready CSV/JSON in `figures/data/` and cross-checked against `results/` tables in
  `FIGURE-VALIDATION-REPORT.md` §3.

## Updating figures

Never edit exported figures by hand. Modify `src/afm_quality/figures.py` / `plotting.py`, run
`python run.py --figures-only` (or `--all`), re-inspect the rendered PNGs, update `configs/visual_inspection.json`, and run
`python run.py --validate-figures` to refresh `FIGURE-VALIDATION-REPORT.md`.
