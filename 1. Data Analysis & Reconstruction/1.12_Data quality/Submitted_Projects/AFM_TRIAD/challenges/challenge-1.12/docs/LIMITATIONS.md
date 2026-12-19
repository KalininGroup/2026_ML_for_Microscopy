# Limitations and Uncertainty

This file states plainly what the evidence supports and what it does not.

## 1. No real quality labels; cohort-relative score

- The dataset contains **no ground-truth quality grades, no tip-state labels and no replicate image pairs beyond Forward/Backward**.
  The four acquisition sessions (Albert, Bob, Clara, Diana) and filename suffix letters A/B/C are metadata, not verified quality labels,
  and are not used as targets anywhere.
- All reference constants are medians of the 40 clean scans. A score of **75** therefore means "median of this cohort" for each
  sub-score, not an absolute metrological quality level. Comparisons across other instruments, probes, scan sizes or imaging modes are
  unvalidated. No A/B/C quality grades are defined.
- Because every clean real scan has some direction-specific row/column jitter and sub-cohort texture differences, real scores span
  only **64.1–79.3**; the score is designed for relative ranking/reward, not for a wide absolute 0–100 visual spread on clean data.

## 2. Controlled corruptions are perturbations, not experimental proof

- Noise, row offsets, row gain, spikes and blur are synthetic perturbations applied to real scans (in memory; raw files untouched).
  They test sensitivity, monotonicity and complementarity under known ground truth, not whether the score tracks an independent
  physical quality standard. In particular:
  - line artifacts are modelled as **direction-specific** (independent F/B). Real scan-line artifacts that affect both directions
    identically are not detected (see below);
  - spikes are single-pixel outliers added to one direction. Multi-pixel clusters, scratches or tip-shaped double tips are not modelled;
  - blur is isotropic Gaussian, whereas real resolution loss from tip wear is anisotropic and often directional;
  - noise is white Gaussian, whereas real noise can be coloured or 1/f-like.
- Corruptions are not independent experimental replicates; the 40-scan cohort spread (IQR / p05–p95) is reported instead of sampling
  confidence intervals for corruption realisations.

## 3. Method-blind cases (reported in Figure 8 and the Evaluation Report)

1. **Shared artefacts.** A stripe or corrugation reproduced identically in Forward and Backward (shared-stripe diagnostic) is treated
   as genuine structure at mild severity: median Q 76.3 at γ=0.2 vs clean cohort median 75.5; only 5/40 scans decrease. At γ≥0.4
   Q drops (46.1 / 20.6) mainly through heteroscedastic outlier flags and consistency loss. No trace–retrace metric can in principle
   separate shared scan artifacts from real horizontal topography without an external reference.
2. **Flat, low-detail clean scans.** The Detail pillar deliberately penalises absence of reproducible detail. A clean scan with weak
   fine texture such as **Bob_B_2** (Q 65.2, Detail 63.9, Noise 75.1) falls below the cohort median; "low score" here does not
   mean "noisy" or "artefactual". Users interested only in cleanliness should read the Noise/Line sub-scores directly.
3. **Mild smoothing trade-off.** Gaussian blur σ = 0.5–1.5 px raises Q for **all 40 scans** (+1.6% to +3.5% median; Q never drops
   below clean at these levels) because noise/line penalties improve faster than detail decreases. Q clearly falls below clean for
   σ ≥ 4 px (95% of scans; 100% at σ ≥ 6 px, median −25.9% / −37.1%). If a strictly monotonic smoothing penalty is needed, use the
   Detail sub-score or a sharpness metric instead of Q.
4. **Spike detection limit.** The 6σ_n half-difference threshold flags spikes only when `A/2 > 6σ_n` (≈ 1.1 nm total at cohort-median
   noise). At amplitude 1×Rq (density 10⁻³), 29/40 scans show zero flagged pixels, 8/40 flag 1–5 px, 3 rough scans are partially
   penalised; median ΔQ is −0.02%. Detection is reliable from 4×Rq upward (median −37%, 40/40 scans).
5. **Row-gain vs outlier coupling.** At large γ (0.4–0.8) multiplicative row gain makes half-difference noise heteroscedastic, so the
   6σ outlier channel partly contributes to the line penalty alongside the row-offset term. This is physically reasonable (outliers
   relative to a global noise floor) but means the Line sub-score is not purely an offset measure.
6. **Coarse vs fine detail.** Detail uses fixed 0.8 (mid) / 0.2 (coarse) geometric weights selected a priori after pilot inspection;
   they are not fitted to labels. Other applications (e.g. atomic terraces with little mid-band texture) might prefer different bands.

## 4. Not claimed

- **No verified tip-degradation detection.** All 40 files share one probe model and one `probe_uuid`; there is no time series with
  documented tip changes or independent tip-characterisation measurements. The score is *suitable* as a reward/criterion because it is
  deterministic, physical and smooth, but tip-degradation tracking remains to be validated with dedicated data.
- **No absolute quality certification**; no claim that high Q implies a "better" surface physically.
- **No raw data redistribution.** NHF files remain read-only in `G:\michack-afm\datasets\1.12\`; figures/data contain derived tables only.
- **Not executed here:** demo-video recording, official submission upload, and any multi-instrument validation (human-only or out of scope).

## 5. Practical/engineering limitations

- Input must be paired line-based Forward/Backward Topography of equal shape (> 32 × 32 px); single-direction images cannot be scored.
- The score assumes lateral pixel calibration only for the nominal nm-scale interpretation of band sigmas; scaling pixel size changes the
  physical band range and would require re-calibration.
- Figure raster panels are embedded at 600 DPI in PDF/SVG (vector text/axes remain vector); vector-only microscopy panels are impossible
  for pixel data.
- Full `run.py --all` runtime is ~20–25 min on the shared 6 GB CPU environment (single process, modest RAM); figures alone take ~3 min.
