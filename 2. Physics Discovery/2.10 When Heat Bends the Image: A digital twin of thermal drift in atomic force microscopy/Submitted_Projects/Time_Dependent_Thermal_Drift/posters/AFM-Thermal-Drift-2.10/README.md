# AFM Thermal Drift & Raster-Scan Distortion — ISO A0 conference poster (Challenge 2.10)

**Deliverable:** ISO A0 portrait (841 x 1189 mm), three-column academic research poster.
**Title:** Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy.
**Status:** produced, print-preflight passed, final preview visually inspected. Internal research deliverable; no separate AFM TRIAD platform poster.

## Files
| File | Purpose |
|---|---|
| `AFM-Thermal-Drift-2.10-A0.pdf` | Print-ready vector PDF: exact A0 page size, embedded Type 42 Times New Roman Regular + Bold subsets, vector text + 8 raster figure panels from verified data |
| `AFM-Thermal-Drift-2.10-A0_preview.png` | Digital preview rendered from the same layout (3973 x 5617 px, ~120 dpi) |
| `poster.py` | Editable poster source (layout, content, typography; matplotlib vector PDF) |
| `poster_lib_local.py` | Local copy of the shared three-column A0 layout engine, so the folder is standalone-editable |
| `preflight.json` | Actual preflight result (`automated_preflight_pass: true`) |
| `assets/` | Poster-scale figures (`fig01.png` … `fig08.png`) copied from the verified Challenge 2.10 figure outputs |
| `provenance/` | Source-figure provenance: `PROVENANCE.json`, `PROJECT_FIGURE_CAPTIONS.md` |

## Scientific content and provenance
- All numbers are actual values from the Challenge 2.10 four-node coupled thermal RC digital twin with **illustrative assumed parameters** (synthetic, uncalibrated; see `challenge-2.10/results/`).
- Headline results shown: nominal peak lateral drift |dx| = 0.214 µm, |dy| = 0.164 µm, vertical |dz| = 166.99 nm; vertical drift still grows **+56.81 nm** during the flat 300 s hold; held-out programme peak |dx| = 0.2695 µm; DOP853 vs matrix-exponential max |ΔT| = 1.84e-9 °C.
- Sections cover background and research question; model and physical assumptions; virtual sensor suite; timed 256×256 raster-scan distortion; isolated thermal mechanisms; parameter sweeps and held-out programme; numerical validation (27 tests passed); limitations, conclusions, and references. No new data or invented results.
- Figures are the verified Challenge 2.10 figure set (also produced as PNG/TIFF/PDF/SVG in the standalone project); this poster uses the PNG panels embedded at poster scale.

## Style compliance
- White academic page; Times New Roman Regular + Bold only; bold black section headings; three columns; no colored header bands, KPI cards, badges, or dashboard elements.
- Automated preflight: `automated_preflight_pass = true`; 1 page; 841.0 x 1189.0 mm; all fonts embedded (`TimesNewRomanPSMT`, `TimesNewRomanPS-BoldMT`); 8 raster figure XObjects; 8,428 text characters extracted; title and keywords (`limitations`, `conclusion`, `references`, `held-out`, `validation`, `plateau`) present in text.
- Visual inspection of the final preview: title fits within margins at 52 pt; columns aligned; figures and captions readable; no overlap or clipping; columns end 176/273/276 mm above page bottom.

## Limitations
- The digital twin is synthetic with assumed illustrative parameters; there is no experimental AFM validation in this project, and the poster states this explicitly.
- Preflight + on-screen visual inspection were performed; no physical plotter proof was made.
- Internal research deliverable for owner review before public upload/submission.

## Regenerate
```powershell
Set-Location G:\michack-afm\deliverables\posters\AFM-Thermal-Drift-2.10
$py = "G:\michack-afm\.venv\Scripts\python.exe"
& $py poster.py
& $py ..\shared\preflight_poster.py AFM-Thermal-Drift-2.10-A0.pdf AFM-Thermal-Drift-2.10-A0_preview.png preflight.json --title "Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy" --keywords "limitations,conclusion,references,held-out,validation,plateau"
```
