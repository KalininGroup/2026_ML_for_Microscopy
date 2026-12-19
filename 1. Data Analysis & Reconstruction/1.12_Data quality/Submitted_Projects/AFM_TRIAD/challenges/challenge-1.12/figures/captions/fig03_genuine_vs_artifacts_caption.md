# Figure 3 — Genuine surface detail versus noise and artefacts on one real scan

**What is shown.** Panels (a)–(h): the real scan Bob_A_19 (session Bob, 1 µm × 1 µm, scale bar 200 nm) shown as the
trace–retrace average T in nm on a shared display range (1st–99th percentile of the clean T): (a) clean, and seven controlled
corruptions regenerated from the stored seeds: (b) additive noise α=1.0, (c) row offsets β=0.2, (d) row gain γ=0.2,
(e) spikes density 10⁻³ (amplitude 8·Rq), (f) mild blur σ=0.75 px, (g) heavy blur σ=6.0 px, (h) shared stripe γ=0.4.
Panel (i) reports the total score and four sub-scores (0–100, annotated; blue shading = value). Results: Clean experimental scan Q=77.5 (D 86.4, N 75.1, L 58.4, C 79.2); Additive noise, α = 1.0 Q=33.6 (D 87.0, N 5.9, L 31.2, C 30.9); Row offsets, β = 0.2 Q=52.4 (D 86.0, N 75.0, L 5.8, C 66.4); Row gain, γ = 0.2 Q=60.7 (D 87.2, N 74.1, L 13.9, C 70.3); Spikes, density 10$^{-3}$ Q=48.5 (D 86.4, N 75.1, L 2.8, C 75.0); Mild blur, σ = 0.75 px Q=80.6 (D 84.6, N 84.3, L 64.6, C 82.2); Heavy blur, σ = 6.0 px Q=67.0 (D 39.0, N 99.7, L 87.5, C 98.7); Shared stripe, γ = 0.4 Q=53.8 (D 94.0, N 76.4, L 3.5, C 86.3).
The complementary penalties are visible: noise mainly lowers Noise and Consistency; row offsets lower Line/Artifact;
heavy blur raises Noise/Line/Consistency but collapses Detail; the mild blur (f) is a trade-off that slightly raises Q.

**Source data.** `figures/data/fig03_source.csv`, `results/corruption_runs.csv`, `results/real_scores.csv`.
**Provenance.** Real NHF `Bob_A_19.nhf`; corruptions per `configs/corruptions.json` with seeds recorded in `results/corruption_runs.csv`.

---
*Rendering:* Times New Roman Bold (see `figures/font_verification.json`), white background, 600 DPI PNG/TIFF plus PDF/SVG; AFM panels use `interpolation='nearest'` with 200 nm scale bars (1 µm / 500 px = 2 nm per pixel, from NHF scan metadata). All numeric values in this caption were written by the figure script from executed result tables.
