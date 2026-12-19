# Project Summary — Challenge 1.14

**Title:** Evaluating Measurement Preservation in Undersampled AFM Force-Curve Reconstruction
**Official challenge:** 1.14 Force Curve Reconstruction (Héctor Corte-León, Hans Gunstheimer, Nanosurf) — Microscopy Hackathon 3
**Team role:** MTC / AFM TRIAD mission · **Status:** scientifically evaluated on all 9 official files.

## Background and research question
High-speed WaveMode force spectroscopy produces very large data cubes (here up to 262,144 curves × 612 samples per scan direction). Storing fewer samples per curve could reduce data volume, but only if reconstruction preserves both curve shape and the physical quantities extracted from it. We asked: **how much data can be removed while preserving curve accuracy, peak repulsive force and adhesion magnitude, and does a lightweight learned model with training-derived importance sampling outperform conventional interpolation?**

## Data and materials
All **9 official Polymer WMNMA NHF files** (4,947,850,798 bytes = 4.948 GB) were independently inventoried, downloaded and audited. They comprise two map sizes and three curve grids:
- 2 × 256×256-curve maps/scan with 166 or 300 samples per wave period (18 kHz/10 kHz, WM0.8PTD probe);
- 7 × 512×512-curve maps/scan with 612 samples per period (4.9 kHz, SelfAdjust-Air probe; scan sizes 5 or 20 µm).
Force curves were read lazily with NSFopen 2.5.1 and cross-checked structurally with the official `nanosurf` 2.0.7 reader. Calibrated WaveMode force is `interaction(V) × deflection sensitivity(m/V) × spring constant(N/m)`, reported in nN from file metadata; no calibration constants were invented. Each period splits at the closest-approach sample into approach and retract.

## Methodology and experimental design
- **Grouped, leakage-free evaluation:** each force map is divided into four contiguous row bands; one band is held out entirely and the other three bands supply 8,192 PCA-training curves and 1,024 internal validation curves. Each held-out band contributes 1,024 test curves. Across 9 files × 2 scan directions × 4 folds this gives **73,728 held-out curves per method/mask/fraction** (2,359,296 curve-method-mask evaluations in total).
- **Retained fractions:** 50%, 25%, 10%, 5% of samples per curve (plus 100% identity). Examples: 166 → 83/42/17/8 samples; 612 → 306/153/61/31 samples.
- **Sampling masks:** (i) uniform grid including endpoints; (ii) training-derived D-optimal importance mask from pivoted QR of the training PCA basis, with endpoints anchored. Only `(training basis, k)` enter the mask; test curves never choose samples.
- **Methods:** linear interpolation, PCHIP, natural cubic spline (baselines); low-rank ridge-PCA with rank in {4,8,12,16} and ridge in {1e-6,1e-4,1e-2,1e-1} selected by training-only validation RMSE.
- **Scientific measurements:** peak repulsive force (max on approach through closest approach) and adhesion magnitude (−min on retract), with identical definitions for original and reconstructed curves. Errors: RMSE, MAE, nRMSE, R²; measurement MAE/RMSE/bias/correlation; retained payload bytes; runtime; paired win rates.

## Results
**Curve reconstruction and physical measurement (pooled held-out means; n = 73,728 curves per row):**

| Retained | Mask | Method | RMSE (nN) | nRMSE (%) | Peak MAE (nN) | Adhesion MAE (nN) |
|---|---|---|---:|---:|---:|---:|
| 50% | uniform | Cubic spline | **0.0235** | **0.182** | **0.0150** | **0.0106** |
| 50% | uniform | Low-rank PCA | 0.1609 | 0.954 | 0.1062 | 0.1260 |
| 25% | uniform | Cubic spline | **0.0757** | **0.507** | **0.0497** | **0.0244** |
| 25% | uniform | Low-rank PCA | 0.1616 | 0.963 | 0.1067 | 0.1262 |
| 10% | uniform | Cubic spline | 0.1883 | 1.730 | **0.0926** | **0.0562** |
| 10% | uniform | Low-rank PCA | **0.1820** | **1.238** | 0.1112 | 0.1404 |
| 5% | uniform | Cubic spline | 0.9501 | 6.425 | 0.3423 | 0.3954 |
| 5% | uniform | PCHIP | 0.9121 | 6.309 | 0.4358 | 0.4245 |
| 5% | uniform | Low-rank PCA | 0.3689 | 2.316 | **0.1426** | 0.4133 |
| 5% | importance | Low-rank PCA | **0.2470** | **1.641** | 0.1609 | **0.1765** |

1. **At 25–50% retention, conventional interpolation wins.** Uniform cubic spline achieves the lowest curve RMSE and measurement MAE; PCA rank ≤16 has a residual floor (~0.16–0.23 nN) because it explains a median ~99.4% of training variance.
2. **At 10% uniform retention, results are mixed.** PCA gives slightly lower RMSE (0.182 vs 0.188 nN) and higher R², but cubic spline gives clearly lower peak (0.0926 vs 0.1112 nN) and adhesion (0.0562 vs 0.1404 nN) errors; cubic also gives lower RMSE in 7 of 9 files (the two smaller maps favour PCA). Paired win rate for PCA vs cubic at 10% is 39.65% vs 60.35%.
3. **At 5% retention, low-rank PCA is clearly useful for curves and peak force.** PCA + uniform cuts RMSE from 0.91–0.95 nN (interpolation baselines) to 0.369 nN and peak MAE from 0.342–0.438 to 0.143 nN; PCA beats PCHIP on 92.15% of curves. However, uniform-sampled PCA adhesion error (0.413 nN) is not better than baselines (0.395–0.425 nN).
4. **Training-derived importance sampling pays off at 5% for PCA.** It lowers PCA RMSE to 0.247 nN (win vs uniform on 80.32% of curves) and adhesion MAE to 0.177 nN, at a small peak-MAE cost (0.161 vs 0.143 nN). It is not a universal improvement: at 10% uniform PCA is better (RMSE 0.182 vs 0.231 nN), and at 25–50% importance loses on >99.8% of curves. Applied to local interpolators, the clustered mask causes large unsampled gaps and severe errors (e.g., cubic at 50%: 0.0235 → 1.8246 nN).
5. **Data reduction (estimated raw int16 curve payload):** 50%/25%/10%/5% retention reduces payload by 50%/75%/90%/95%. Example F03 (612 samples): 641.7 MB raw curve payload → 64.0 MB at 10% or 32.5 MB at 5%, plus only ~34–43 kB per PCA model (total reduction 94.93% at 5%). At 5%, retained curve payload is 4.74% of the original 686.1 MB NHF file (3.82% for F01, 4.37% for F02). PCA reconstruction is fastest (~0.012–0.026 ms/curve vs up to 0.11 ms/curve for PCHIP/cubic at 50%).

## Discussion and failure cases
No single configuration dominates every scientific measurement: uniform cubic spline is preferable when ≥10% of samples are kept or when adhesion accuracy at 10% matters; low-rank PCA is preferable at 5% for curve shape and peak force, and with training-derived importance sampling also for adhesion magnitude. Worst held-out curves at 5% show sharp peaks or adhesion dips missed between samples (e.g., PCHIP misses an adhesion dip with 2.95 nN error while its global RMSE is only 1.04 nN; cubic misses a 3.245 nN peak entirely, predicting 0.487 nN). Anomalous oscillatory pixels produce extreme PCA errors (worst RMSE 7.03 nN, worst adhesion error up to 34.93 nN), so pooled means must be read with worst-case tables (`results/failure_cases.csv`, Fig. 6).

## Limitations
Offline subsampling only; no instrument acquisition-time or hardware validation. Force is calibrated WaveMode NMA interaction force, not independent quasi-static spectroscopy. PCA is fitted per acquisition file/direction because files differ in sampling grid, probe and calibration. Rank cap 16, 8,192 training curves/fold and 1,024 test curves/fold are declared design choices. Raw data redistribution rights are not established. All nine files were processed but not every one of the millions of curves was individually tested. Results do not establish universal method superiority.

## Conclusion
Low-rank PCA reconstruction is a practical option when curves are sampled at very low fractions (5%): it roughly halves-to-thirds curve and peak-force errors relative to interpolation baselines, and training-derived importance sampling further reduces curve and adhesion errors. At ≥10% retained samples, cubic spline remains a strong and often better baseline for both curves and physical measurements. Reported payload reductions (~90–95%) are estimated from raw sample counts; instrument-level savings remain to be tested.

## Reproducibility and references
Code/entry point: `run.py`; engine `src/force_recon/`; pinned `requirements.txt`; config `configs/experiment.json`; tests `tests/`; raw results `results/`; figures `figures/` (600 dpi PNG/TIFF + vector PDF/SVG + source CSVs). Official challenge README and dataset link: KalininGroup/2026_ML_for_Microscopy Challenge 1.14; Drive folder `1unetbnQ4xjkuG20zNpOVhn8xD7q-akBs`. Software: NSFopen 2.5.1, Nanosurf Python 2.0.7, NumPy 2.4.6, SciPy 1.17.1. Methods: Fritsch & Carlson (1980) PCHIP; Jolliffe (2002) PCA. Full list in `docs/REFERENCES.md`.
