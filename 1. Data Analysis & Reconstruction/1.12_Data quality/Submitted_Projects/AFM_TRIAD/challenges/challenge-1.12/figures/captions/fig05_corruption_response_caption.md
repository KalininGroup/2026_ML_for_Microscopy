# Figure 5 — Score response to controlled corruptions across all 40 real scans

**What is shown.** Median quality score Q (solid navy line, filled circles) with interquartile band (shaded) as a function
of corruption severity for six independent families applied to every real scan: (a) additive Gaussian noise (σ per direction =
α·Rq), (b) direction-specific per-row offsets (β·Rq), (c) per-row log-normal gain stripes (γ, independent in F and B),
(d) single-pixel direction-specific spikes versus density (amplitude 8·Rq), (e) spike amplitude versus Rq at density 10⁻³,
(f) isotropic Gaussian blur σ (px). Dotted thin lines are medians within each session (Albert, Bob, Clara, Diana);
dashed grey line = clean median Q. Every corruption was run on all 40 real NHF scans (n=40 per point).
Summary: additive noise: Q median 70.5 at lowest level → 17.3 at highest (-76.1%; clean > corrupted for 100.0% of scans); row offsets: Q median 73.3 at lowest level → 40.3 at highest (-45.4%; clean > corrupted for 100.0% of scans); row-gain stripes: Q median 74.0 at lowest level → 49.0 at highest (-31.8%; clean > corrupted for 100.0% of scans); spikes (density): Q median 72.9 at lowest level → 22.1 at highest (-70.1%; clean > corrupted for 100.0% of scans); spikes (amplitude): Q median 75.2 at lowest level → 44.8 at highest (-39.5%; clean > corrupted for 100.0% of scans); gaussian blur: Q median 76.6 at lowest level → 46.6 at highest (-37.1%; clean > corrupted for 100.0% of scans). For blur, median Q runs from clean 75.5 to a peak at σ=1 px (77.6) and then down to 46.6 at σ=8 px (-37.1%).

**Source data.** `figures/data/fig05_pooled_source.csv`, `figures/data/fig05_session_source.csv`
(full per-scan table: `results/corruption_runs.csv`).
**Provenance.** Corruptions defined in `configs/corruptions.json`, deterministic per-scan seeds in `results/corruption_runs.csv`.

---
*Rendering:* Times New Roman Bold (see `figures/font_verification.json`), white background, 600 DPI PNG/TIFF plus PDF/SVG; AFM panels use `interpolation='nearest'` with 200 nm scale bars (1 µm / 500 px = 2 nm per pixel, from NHF scan metadata). All numeric values in this caption were written by the figure script from executed result tables.
