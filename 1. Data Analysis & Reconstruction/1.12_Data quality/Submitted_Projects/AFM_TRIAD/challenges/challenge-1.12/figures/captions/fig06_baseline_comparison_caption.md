# Figure 6 — Proposed score versus conventional baselines across corruption families

**What is shown.** Two heatmaps over six corruption families (columns) and five metrics (rows): proposed Q, roughness-based
smoothness (oriented as −Rq, so smoother = "better"), roughness/noise SNR, Laplacian variance and Brenner gradient
(oriented so higher = "sharper/better"). (a) Median Spearman rank correlation ρ between severity (clean + all levels) and the
oriented metric over 40 scans, with colour = penalty strength −ρ; red numbers mark wrong-direction responses (ρ > −0.2).
(b) Fraction of scans where the clean metric exceeds the corrupted metric at the most severe level (ideal 1.00; red < 0.50).
Proposed Q: noise ρ=-1.00 (≤−0.8 in 100%); row_offsets ρ=-1.00 (≤−0.8 in 100%); row_gain ρ=-1.00 (≤−0.8 in 100%); spikes_density ρ=-1.00 (≤−0.8 in 100%); spikes_amplitude ρ=-1.00 (≤−0.8 in 98%); blur ρ=-0.65 (≤−0.8 in 18%); shared_stripe ρ=-0.60 (≤−0.8 in 12%). Baselines fail in distinct ways: −Rq rewards strong blur and can be fooled by noise; Laplacian and
Brenner gradients reward additive noise and spikes as "extra sharpness"; SNR is useful for noise but not for line or detail loss.
Full numbers are in `results/metric_severity_correlation.csv` and `results/corruption_metric_summary.csv`.

**Source data.** `figures/data/fig06_source.csv`, `results/metric_severity_correlation.csv`, `results/corruption_metric_summary.csv`.
**Provenance.** All baselines computed from the identical plane-detrended arrays and features as Q (no re-implementation drift).

---
*Rendering:* Times New Roman Bold (see `figures/font_verification.json`), white background, 600 DPI PNG/TIFF plus PDF/SVG; AFM panels use `interpolation='nearest'` with 200 nm scale bars (1 µm / 500 px = 2 nm per pixel, from NHF scan metadata). All numeric values in this caption were written by the figure script from executed result tables.
