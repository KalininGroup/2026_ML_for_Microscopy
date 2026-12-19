# Figure 2 — Schematic workflow of the multicomponent AFM image-quality score

**What is shown.** A vector flow diagram (no microscopy data; generated with matplotlib shapes) of the scoring pipeline:
(1) input of the Forward/Backward Topography pair in nm; (2) OLS plane removal per direction without smoothing, forming the
trace–retrace average T=(F+B)/2 and half-difference H=(F−B)/2; (3) two DoG band-pass scales (mid σ=1–4 px ≈ 2–8 nm,
coarse σ=4–12 px ≈ 8–24 nm); (4) four complementary features mapped to sub-scores anchored at 75 for the
cohort median (no quality labels): Detail (coherent cross-direction RMS, geometric combination of scales with weights
0.8/0.2), Noise (MAD of H after row/column-median removal),
Line/Artifact (direction-specific row/column offsets and 6σ outliers), Consistency (mid-band trace–retrace NCC); and
(5) weighted geometric mean Q = 100·(D/100)^0.40·(N/100)^0.20·(L/100)^0.15·(C/100)^0.25.
Calibration constants come from cohort medians of the 40 real scans: c50_mid=0.1103 nm, c50_coarse=0.0956 nm,
n50=0.0895 nm, row50=0.0138 nm, col50=0.0082 nm, NCC50=0.743.

**Source data.** `figures/data/fig02_parameters.json`, `configs/scoring.json`, `configs/calibration.json`.
**Provenance.** Schematic (pure vector SVG; zero raster panels); parameters from executed configuration.

---
*Rendering:* Times New Roman Bold (see `figures/font_verification.json`), white background, 600 DPI PNG/TIFF plus PDF/SVG; AFM panels use `interpolation='nearest'` with 200 nm scale bars (1 µm / 500 px = 2 nm per pixel, from NHF scan metadata). All numeric values in this caption were written by the figure script from executed result tables.
