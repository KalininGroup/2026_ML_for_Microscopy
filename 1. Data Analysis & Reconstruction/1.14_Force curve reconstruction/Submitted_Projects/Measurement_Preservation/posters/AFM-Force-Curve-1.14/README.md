# AFM Force-Curve Reconstruction — ISO A0 conference poster (Challenge 1.14)

**Deliverable:** ISO A0 portrait (841 x 1189 mm), three-column academic research poster.
**Title:** Evaluating Measurement Preservation in Undersampled AFM Force-Curve Reconstruction.
**Status:** produced, print-preflight passed, final preview visually inspected. Internal research deliverable; no separate AFM TRIAD platform poster.

## Files
| File | Purpose |
|---|---|
| `AFM-Force-Curve-1.14-A0.pdf` | Print-ready vector PDF: exact A0 page size, embedded Type 42 Times New Roman Regular + Bold subsets, vector text + 6 raster figure panels from verified data |
| `AFM-Force-Curve-1.14-A0_preview.png` | Digital preview rendered from the same layout (3973 x 5617 px, ~120 dpi) |
| `poster.py` | Editable poster source (layout, content, typography; matplotlib vector PDF) |
| `make_assets.py` | Regenerates poster-scale figure panels from the verified Challenge 1.14 figure source CSVs / summary table; copies provenance |
| `poster_lib_local.py` | Local copy of the shared three-column A0 layout engine, so the folder is standalone-editable |
| `preflight.json` | Actual preflight result (`automated_preflight_pass: true`) |
| `assets/` | Poster-scale figures (`p_methods.png`, `p_baselines.png`, `p_curves.png`, `p_error.png`, `p_measurement.png`, `p_failures.png`; `p_parity.png` also generated but unused in final layout) |
| `provenance/` | Exact source-data CSVs copied from `challenge-1.14/figures/source_data/` + `summary_method.csv` |

## Scientific content and provenance
- All numbers are actual values from the Challenge 1.14 evaluation on all 9 official groups/NHF files (73,728 held-out curves per condition, grouped row-band hold-out; see `challenge-1.14/results/`).
- Headline results shown: at 5% retained samples PCA RMSE 0.369 nN (uniform) or 0.247 nN (training-only pivoted-QR importance mask) vs 0.912 nN PCHIP and 0.950 nN cubic; at 10% uniform PCA 0.182 vs cubic 0.188 nN, but cubic is better for peak/adhesion measurements; at ≥25% uniform cubic spline wins. Estimated raw int16 payload reduction ~90–95% — an offline subsampling study, not an instrument speed-up claim.
- Figures are re-plotted from the verified source CSVs at larger typography for A0 legibility: methods/protocol schematic; baseline bars at 5%; original vs reconstructed curves; RMSE vs retained fraction; peak-force/adhesion MAE vs retained fraction; worst-case failure curves. No new data or invented results.
- Sections: 01 Background & research question; 02 Data, calibration & NHF reader verification; 03 Grouped leakage-free experimental design; 04 Baseline comparison at 5%; 05 Evaluation metrics, data accounting & reproducibility; 06 Curve reconstruction results; 07 Data reduction vs physical-measurement accuracy; 08 Failure cases; 09 Data reduction, discussion, limitations, conclusions, references.
- References: official Challenge 1.14 README (KalininGroup/2026_ML_for_Microscopy, MIT repo); official dataset Drive folder `1unetbnQ4xjkuG20zNpOVhn8xD7q-akBs` (accessed 17 Dec 2026); NSFopen 2.5.1; Nanosurf Python 2.0.7; Fritsch & Carlson (1980); Jolliffe (2002); Golub & Van Loan (2013).

## Style compliance
- White academic page; Times New Roman Regular + Bold only; bold black section headings; three columns; no colored header bands, KPI cards, badges, or dashboard elements.
- Automated preflight: `automated_preflight_pass = true`; 1 page; 841.0 x 1189.0 mm; all fonts embedded (`TimesNewRomanPSMT`, `TimesNewRomanPS-BoldMT`); 6 raster figure XObjects; 10,512 text characters extracted; title and keywords (`limitations`, `conclusion`, `references`, `failure cases`, `data reduction`, `adhesion`) present in text.
- Visual inspection of the final preview: header/title clear; three columns aligned; no overlapping text or clipped elements; Figure 6 titles shortened to avoid collision; a take-home callout balances column 3; columns end 114/93/139 mm above page bottom.

## Limitations
- Offline subsampling evaluation only; no instrument acquisition speed-up tested; calibrated WaveMode interaction force is not independent quasi-static spectroscopy.
- Preflight + on-screen visual inspection were performed; no physical plotter proof was made.
- Raw dataset redistribution permission unestablished: this poster is an internal research deliverable for owner review before public upload/submission.

## Regenerate
```powershell
Set-Location G:\michack-afm\deliverables\posters\AFM-Force-Curve-1.14
$py = "G:\michack-afm\.venv\Scripts\python.exe"
& $py make_assets.py
& $py poster.py
& $py ..\shared\preflight_poster.py AFM-Force-Curve-1.14-A0.pdf AFM-Force-Curve-1.14-A0_preview.png preflight.json --title "Evaluating Measurement Preservation in Undersampled AFM Force-Curve Reconstruction" --keywords "limitations,conclusion,references,failure cases,data reduction,adhesion"
```
