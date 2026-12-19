# METRIX scientific poster (ISO A0 portrait)

| File | What it is |
|---|---|
| `METRIX-Poster-A0.pdf` | Print-ready, 841 × 1189 mm, 1 page. Text is vector (TrueType Times New Roman Bold embedded); figures are embedded at about 240 dpi at placed size. |
| `METRIX-Poster-A0.png` | 150 dpi preview (4966 × 7021 px). |
| `METRIX-Poster-A0.pptx` | Editable source: one A0 slide with the same layout (python-pptx text boxes and placed images, Times New Roman Bold). The workflow diagram is a 300 dpi PNG in the PPTX; it is vector in the PDF. |
| `build_poster.py` | Reproducible builder for all three files. |
| `assets/` | Images exactly as placed (resized copies of the source figures), the QR code and the workflow diagram. They are regenerated on every build. |

## Rebuild

```
C:\Python314\python.exe poster\build_poster.py            # full build (about 1.5–3 min)
C:\Python314\python.exe poster\build_poster.py --layout   # layout/fit check only
```

The script reads the current figure PNGs at build time, so rerunning it picks up regenerated figures. If a figure's aspect ratio changes, `fit()` shrinks the figures in a column until the poster fits inside the 24 mm margin, and the log line `fit: ...` reports the scale that was used.
Requirements: matplotlib, Pillow, numpy, python-pptx, qrcode (all already installed; nothing was installed for this poster).

## Visual sources (actual outputs only; nothing synthesised)

Poster-specific panels are drawn by `claude_u1/make_figures.py --poster` into `claude_u1/figures/poster_panels/` at the **physical size they occupy on the poster** (placed 1:1, no rescaling), so their font sizes are the printed sizes: ticks 27 pt, axis labels 33 pt, panel labels 40 pt, annotations 26 pt (smallest 26 pt; see `poster_panels/panel_audit.json`).

- Section 4: `poster_panels/p_segmentation.png` (2 held-out ROIs: BSE-low, mask overlay, reference, FP/FN; central 1024 x 576 px crop shown, values for the full ROI).
- Section 5: `poster_panels/p_gross_failure.png` (AsCast_Detail_Nital: REQUEST BSE-high, ABSTAIN) and `poster_panels/p_bse_compare.png` (Q980_9h_AC_Overview_Nital BSE-low vs BSE-high, zoom + mask; 0/12 5 pp outcome changes).
- Section 6: `poster_panels/p_policies_2x2.png` (+ vector `.pdf`): Fig. 7 recomposed as 2 x 2 (A) all-region MAE, (B) accepted coverage, (C) wrong stops, (D) cumulative cost proxy; same sources and values as fig7 (`results/v1_outer/policies_summary.csv`, `random_rows.csv`, `claude_u1/results/u1_comparison.csv`, `results/supplementary/d_policy_comparison.csv`).
- Section 5 (bottom): the newest `workbench/docs/screenshots/final-2026-12-18/ui2_*abstain*1920x1080.png` at build time (fallback `ui_c_abstain_AsCast_Detail_Nital_1920x1080.png`), cropped to the main working area (sidebar and bottom strip removed).
- Section 3: the workflow diagram is drawn by `draw_workflow()` and follows frozen v1 `decide_final` (T = 0.70).
- The QR code encodes `https://github.com/dFRYXlab/METRIX`.

## Where the numbers come from

All numbers are copied from these files; none are computed in the poster script:
- `docs/EXPECTED-OUTPUT-MATRIX-FINAL.md`: 15 requirements, 9 PASS / 5 PARTIAL; R7 superiority FAIL; 11.32 vs 11.27 pp; 7/11 wrong acceptances; status change for 0/12.
- `claude_u1/figures/CAPTIONS.md`: Fig. 2 errors 0.3, 17.1 and 10.0 pp; 4/12 successes; D_low range 0.54–0.68; 6/7 same-sign errors; D_low 0.92; the Fig. 7 table.
- `README.md`: training-observed bias 11.6–14.6 pp; U1 τ = 5 accepts 0/12.

## Known limitations of the poster

- The Workbench screenshot is placed at about 0.66 of column width (cropped); its UI text is small at print size by nature (it is a 1920 x 1080 screen capture).
- Fig. 7 policy names are set at 27 pt with an 8.6 mm row pitch, so neighbouring labels are close but do not overlap.
- Fig. 6 (U1 intervals) is no longer placed on the poster; U1 is summarised in section 7 and in panels (A)-(D) of section 6.
- Fonts in PowerPoint: explicit line breaks, wrapped with the PDF font metrics. Small reflow differences are possible without Times New Roman. The scientific-contribution box border is not drawn in the PPTX (fill only).
- The poster is a draft for owner review and is not approved for printing or submission.
