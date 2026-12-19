# Figure 7 — Detail preservation and over-smoothing

**What is shown.** (a–d) The real scan Bob_A_19 on a shared height range after Gaussian blur σ = 0, 0.75, 2 and 6 px
(scale bar 200 nm in (a); Q annotated). (e) Median sub-scores versus blur σ across all 40 scans: Detail (teal) falls
monotonically, while Noise (orange), Line/Artifact (amber) and Consistency (purple) improve — illustrating why smoothness alone
must not be rewarded. (f) Median Q (navy, IQR band) versus median roughness Rq (grey dashed, right axis): Q peaks at
σ = 1 px (77.6 vs clean median 75.5); the median at σ = 2 px is essentially equal to clean
(75.5), drops more than 1% below clean first at σ = 3 px (70.0; clean > corrupted for
60% of scans), and reaches 46.6 at σ = 8 px (-38.2% of the
clean median), whereas Rq keeps decreasing
(median 0.387 → 0.255 nm; lower Rq would be ranked "better" by a roughness baseline).
(g) Independent reference-based retention metrics against the clean T: SSIM on the scored mid band (median 0.01 at σ=8),
mid-band RMS ratio (0.08), mid-band correlation (0.27) and full-band SSIM
(0.14). (h) Q versus mid-band RMS ratio over all 400 blur cases (40 scans × 10 σ including clean), coloured by σ.

**Interpretation.** Mild smoothing (σ ≲ 1 px) removes noise while mostly retaining detail and can slightly raise Q; excessive
smoothing (σ ≥ 3–4 px) erases reproducible detail and lowers Q well below the clean median for the cohort
(clean > corrupted for 100% of scans at σ=8 px).

**Source data.** `figures/data/fig07_source.csv`, `results/detail_preservation.csv`.
**Provenance.** Gaussian blur applied identically to the plane-detrended Forward and Backward channels of all 40 real scans;
reference metrics computed against the clean trace–retrace average T.

---
*Rendering:* Times New Roman Bold (see `figures/font_verification.json`), white background, 600 DPI PNG/TIFF plus PDF/SVG; AFM panels use `interpolation='nearest'` with 200 nm scale bars (1 µm / 500 px = 2 nm per pixel, from NHF scan metadata). All numeric values in this caption were written by the figure script from executed result tables.
