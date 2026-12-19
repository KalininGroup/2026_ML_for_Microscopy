# Figure 4 — Distribution of quality features and scores across the 40 real scans

**What is shown.** (a) Total score Q per acquisition session (points = individual scans, n=40; boxes = IQR/median;
dashed line = cohort median 75.5); session medians: Albert 69.9,
Bob 71.5, Clara 75.5, Diana 77.9.
(b) Mid-band coherent detail c_mid versus robust noise σ_n, showing that the four sessions differ mainly in noise level while
reproducible detail varies within sessions. (c) Pearson correlations among Q and the four sub-scores across the 40 scans.
(d) Empirical orientation audit: mid-band NCC between Forward and Backward under the same orientation versus row-flipped,
column-flipped and both-flipped Backward. The same orientation wins for 1/40 scans
(median NCC same 0.74 vs flip rows 0.00, flip cols
0.19, flip both 0.00); flipping columns (row-direction-like
stripe symmetry) is less destructive than flipping rows but still clearly worse.

**Source data.** `figures/data/fig04_source.csv`, `results/real_scores.csv`, `results/orientation_audit.csv`.
**Provenance.** All 40 real NHF scans; prefix and suffix characters are metadata only, not quality labels.

---
*Rendering:* Times New Roman Bold (see `figures/font_verification.json`), white background, 600 DPI PNG/TIFF plus PDF/SVG; AFM panels use `interpolation='nearest'` with 200 nm scale bars (1 µm / 500 px = 2 nm per pixel, from NHF scan metadata). All numeric values in this caption were written by the figure script from executed result tables.
