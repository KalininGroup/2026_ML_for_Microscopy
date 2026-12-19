# AFM Image Quality Assessment — ISO A0 conference poster (Challenge 1.12)

**Deliverable:** ISO A0 portrait (841 x 1189 mm), three-column academic research poster.
**Title:** Distinguishing Genuine Surface Features from Noise and Artifacts in Atomic Force Microscopy.
**Status:** produced, print-preflight passed, final preview visually inspected. Internal research deliverable; no separate AFM TRIAD platform poster.

## Files
| File | Purpose |
|---|---|
| `AFM-Image-Quality-1.12-A0.pdf` | Print-ready vector PDF: exact A0 page size, embedded Type 42 Times New Roman Regular + Bold subsets, vector text + 8 raster figure panels from verified data |
| `AFM-Image-Quality-1.12-A0_preview.png` | Digital preview rendered from the same layout (3973 x 5617 px, ~120 dpi) |
| `poster.py` | Editable poster source (layout, content, typography; matplotlib vector PDF) |
| `poster_lib_local.py` | Local copy of the shared three-column A0 layout engine, so the folder is standalone-editable |
| `preflight.json` | Actual preflight result (`automated_preflight_pass: true`) |
| `assets/` | Poster-scale figures (`fig01.png` … `fig08.png`) copied from the verified Challenge 1.12 figure outputs |
| `provenance/` | `PROVENANCE.json` and `PROJECT_FIGURE_MANIFEST.csv` for exact source-figure traceability |

## Scientific content and provenance
- All numbers are actual values from the Challenge 1.12 evaluation on 40 real silicon NHF scans and 1,480 controlled corruptions (see `challenge-1.12/results/`).
- Interpretable score Q = 100·(D/100)^0.40·(N/100)^0.20·(L/100)^0.15·(C/100)^0.65, with cohort-median calibration only. Cohort median Q = **75.53** (range 64.09–79.25). All six corruption families reduce Q at maximum severity for 40/40 scans; heavy blur (σ = 8 px) lowers median Detail 74.9→15.4 and Q to 46.6.
- Documented failure modes are shown explicitly: mild blur (σ ≤ 1.5 px) raises Q; mild shared stripes are not penalised; flat clean scans score lower. The score is **not** a verified tip-degradation detector and there are no verified real quality labels.
- Sections cover background and research question; data provenance and NHF reader verification; component design; corruption suite; cohort calibration; results; failure cases; limitations, conclusions, and references. No new data or invented results.
- Figures are the verified Challenge 1.12 figure set (also produced as PNG/TIFF/PDF/SVG in the standalone project); this poster uses the PNG panels embedded at poster scale. Raw NHF files are not redistributed.

## Style compliance
- White academic page; Times New Roman Regular + Bold only; bold black section headings; three columns; no colored header bands, KPI cards, badges, or dashboard elements.
- Automated preflight: `automated_preflight_pass = true`; 1 page; 841.0 x 1189.0 mm; all fonts embedded (`TimesNewRomanPSMT`, `TimesNewRomanPS-BoldMT`); 8 raster figure XObjects; 9,392 text characters extracted; title and keywords (`limitations`, `conclusion`, `references`, `corruption`, `baseline`, `failure`) present in text.
- Visual inspection of the final preview: title fits at 54 pt; columns aligned; figures readable; no overlap or clipping; columns end 256/204/266 mm above page bottom.

## Limitations
- Cohort-relative quality score only; no verified absolute quality ground truth; documented mild-blur and shared-stripe failure modes; not a tip-degradation detector.
- Preflight + on-screen visual inspection were performed; no physical plotter proof was made.
- Internal research deliverable for owner review before public upload/submission; dataset redistribution permission unestablished.

## Regenerate
```powershell
Set-Location G:\michack-afm\deliverables\posters\AFM-Image-Quality-1.12
$py = "G:\michack-afm\.venv\Scripts\python.exe"
& $py poster.py
& $py ..\shared\preflight_poster.py AFM-Image-Quality-1.12-A0.pdf AFM-Image-Quality-1.12-A0_preview.png preflight.json --title "Distinguishing Genuine Surface Features from Noise and Artifacts in Atomic Force Microscopy" --keywords "limitations,conclusion,references,corruption,baseline,failure"
```
