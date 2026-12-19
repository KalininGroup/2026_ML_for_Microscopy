# Figure design standard — Challenge 1.14

Applies the AFM TRIAD scientific-figure directive (Times New Roman Bold, white background, four-sided frames, consistent panel labels, correct units/scale, readable legends, no overlaps/clipping, 600 dpi PNG/TIFF, vector PDF/SVG, actual data only).

## Typography and layout
- Font: **Times New Roman Bold**; resolved file `C:\Windows\Fonts\timesbd.ttf` (`results/figure_font_check.json`). All labels, tick labels, titles, legends, annotations and panel letters use bold Times New Roman (math text uses STIX bold fallback for symbols).
- Background: white (`figure.facecolor`, `axes.facecolor`, `savefig.facecolor` all white; verified white corners on PNG).
- Plot frames: four-sided black spines with inward ticks on all sides (`_frame`).
- Panel labels: consistent "(a)", "(b)", … at each subplot; multi-panel figures read left→right, top→bottom.
- Colours: Okabe–Ito-like palette: Linear grey `#6B6B6B`, PCHIP vermillion `#D55E00`, Cubic spline bluish green `#009E73`, Low-rank PCA blue `#0072B2`; uniform mask solid/filled, importance mask dashed/hatched. Consistent across all figures.
- Physical quantities and units: force in nN, RMSE/MAE in nN, retention in % of wave period, wave period timing in µs, scan size/calibration in SI units from file metadata. Log axes used only for positive error quantities.
- Figure sizes (inches, before tight bbox): Fig1 13.4×7.6; Fig2 15.2×8.8; Fig3 12.4×5.0; Fig4 15.6×9.6; Fig5 13.6×9.4; Fig6 14.4×9.2. Saved at 600 dpi with `bbox_inches="tight"`.
- No AI-generated imagery; Fig1 is a clearly labelled protocol schematic drawn with matplotlib patches; Figs. 2–6 use actual outputs from the executed pipeline.

## Export formats
- PNG: RGBA/RGB 600 dpi (`savefig dpi=600`), compressed by matplotlib.
- TIFF: LZW-compressed RGB 600 dpi (`pil_kwargs={"compression":"tiff_lzw"}`).
- PDF: all-vector paths with TrueType Times New Roman fonts embedded as Type42 subsets (`pdf.fonttype=42`), no raster images.
- SVG: all-vector paths and `<text>` elements (`svg.fonttype="none"`), no `<image>` elements, explicit Times New Roman references.

## Source data, captions, provenance
- Every plotted numeric series is saved as plot-ready CSV in `figures/source_data/` with units in column names; Fig1 is schematic only (no data).
- Captions with actual numerical annotations: `figures/CAPTIONS.md`.
- Per-artifact checksums/sizes/DPI/source mapping: `figures/FIGURE-MANIFEST.csv`.
- Column definitions/units/provenance: `figures/DATA-DICTIONARY.md`.
- Validation procedure/result: `figures/FIGURE-VALIDATION-REPORT.md` and `results/figure_validation.json`.
- Reproducible generation: `python run.py --figures-only` → `src/force_recon/figures.py`; validation: `python scripts/validate_figures.py`.

## Visual inspection and known limitations
- Each final PNG was opened and inspected (6 figures). Issues found during inspection were corrected: duplicate panel labels removed from titles; Fig. 3 note moved off data lines (top-left in uniform panel, bottom-right in importance panel); Fig. 6 failure cases replaced to show four distinct curves rather than repeating the same anomalous pixel.
- Fig. 1 has generous empty space in lower parts of boxes (cosmetic only; text unclipped). PDF/SVG are fully vector; 600 dpi raster sizes are 7,000–9,000 px wide for poster/print legibility.
