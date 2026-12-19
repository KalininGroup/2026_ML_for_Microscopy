# Results — Challenge 1.14

All numbers below are actual pooled results from `results/summary_method.csv` (weighted across 72 strata = 9 files × 2 scan directions × 4 band folds; 73,728 held-out curves per condition; 2,359,296 curve-method-mask evaluations total). Reproduce with `python run.py --all`.

## 1. Curve reconstruction and physical-measurement accuracy (pooled held-out)
| Retained | Mask | Method | RMSE (nN) | nRMSE (%) | R² | Peak-force MAE (nN) | Peak MAE (%) | Adhesion MAE (nN) | Adhesion MAE (%) | Runtime (ms/curve) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% | uniform | Linear | 0.0336 | 0.253 | 0.9998 | 0.0202 | 0.410 | 0.0129 | 0.272 | 0.0413 |
| 50% | uniform | PCHIP | 0.0273 | 0.207 | 0.9999 | 0.0196 | 0.390 | 0.0129 | 0.272 | 0.1103 |
| 50% | uniform | Cubic | **0.0235** | **0.182** | **0.9999** | **0.0150** | **0.303** | **0.0106** | **0.202** | 0.1057 |
| 50% | uniform | PCA | 0.1609 | 0.954 | 0.9977 | 0.1062 | 1.913 | 0.1260 | 1.417 | 0.0262 |
| 25% | uniform | Linear | 0.0931 | 0.700 | 0.9981 | 0.0602 | 1.164 | 0.0318 | 0.629 | 0.0313 |
| 25% | uniform | PCHIP | 0.0829 | 0.623 | 0.9985 | 0.0572 | 1.071 | 0.0318 | 0.629 | 0.0642 |
| 25% | uniform | Cubic | **0.0757** | **0.507** | **0.9994** | **0.0497** | **0.914** | **0.0244** | **0.408** | 0.0636 |
| 25% | uniform | PCA | 0.1616 | 0.963 | 0.9976 | 0.1067 | 1.924 | 0.1262 | 1.424 | 0.0194 |
| 10% | uniform | Linear | 0.3416 | 2.540 | 0.9754 | 0.1480 | 2.582 | 0.0954 | 2.364 | 0.0285 |
| 10% | uniform | PCHIP | 0.2799 | 2.180 | 0.9781 | 0.1430 | 2.517 | 0.0954 | 2.364 | 0.0331 |
| 10% | uniform | Cubic | 0.1883 | 1.730 | 0.9790 | **0.0926** | **1.667** | **0.0562** | **1.647** | 0.0288 |
| 10% | uniform | PCA | **0.1820** | **1.238** | **0.9958** | 0.1112 | 2.044 | 0.1404 | 2.198 | 0.0137 |
| 5% | uniform | Linear | 0.9366 | 6.502 | 0.8876 | 0.4383 | 10.680 | 0.4245 | 12.785 | 0.0280 |
| 5% | uniform | PCHIP | 0.9121 | 6.309 | 0.8925 | 0.4358 | 10.602 | 0.4245 | 12.786 | 0.0255 |
| 5% | uniform | Cubic | 0.9501 | 6.425 | 0.8929 | 0.3423 | 8.737 | 0.3954 | 11.840 | 0.0222 |
| 5% | uniform | PCA | 0.3689 | 2.316 | 0.9841 | **0.1426** | **2.711** | 0.4133 | 4.939 | 0.0120 |
| 5% | importance | Cubic | 3.5679 | 20.913 | 0.0354 | 2.5178 | 44.628 | 1.0492 | 16.104 | 0.0209 |
| 5% | importance | Linear | 1.5056 | 9.459 | 0.8003 | 0.8411 | 15.800 | 0.6023 | 8.724 | 0.0253 |
| 5% | importance | PCHIP | 1.4579 | 9.157 | 0.8080 | 0.8108 | 15.404 | 0.6023 | 8.724 | 0.0214 |
| 5% | importance | PCA | **0.2470** | **1.641** | **0.9928** | 0.1609 | 3.038 | **0.1765** | **2.470** | 0.0121 |
| 10% | importance | PCA | 0.2314 | 1.375 | 0.9952 | 0.1305 | 2.335 | 0.1714 | 1.813 | 0.0133 |
| 25% | importance | PCA | 0.2218 | 1.311 | 0.9956 | 0.1424 | 2.542 | 0.1743 | 1.837 | 0.0178 |
| 50% | importance | PCA | 0.2288 | 1.351 | 0.9950 | 0.1031 | 1.866 | 0.2509 | 2.557 | 0.0238 |

(Full 32-row table: `results/summary_method.csv`.)

### Main findings
1. **High retention (25–50%): conventional interpolation wins.** Uniform cubic spline gives the lowest curve RMSE and physical-measurement errors at 50% and 25%. PCA with rank ≤16 has a residual floor (~0.16–0.23 nN RMSE) because truncating the PCA basis leaves ~0.5–1.4% of variance unexplained even at 50%; more PC components would be needed to match cubic at high retention.
2. **10% retained: mixed / method-dependent.** Pooled RMSE is nearly tied between uniform PCA (0.1820 nN, lower nRMSE 1.24%, higher R² 0.9958) and uniform cubic spline (0.1883 nN, nRMSE 1.73%, R² 0.9790). Cubic spline is clearly better for physical measurements (peak 0.0926 vs 0.1112 nN; adhesion 0.0562 vs 0.1404 nN). Per-file, PCA is better at 10% on the two smaller WM0.8PTD maps (F01: 0.120 vs 0.296 nN; F02: 0.129 vs 0.495 nN), while cubic is better on most larger SelfAdjust-Air maps (e.g., F03: 0.107 vs 0.270; F05: 0.071 vs 0.139; F08: 0.193 vs 0.179 is the exception). No single method dominates at 10%.
3. **5% retained: low-rank PCA becomes clearly useful for curves and peak force, but not for uniform-sampled adhesion.** Uniform PCA has ~2.5× lower curve RMSE than the best interpolation baseline (0.3689 vs 0.9121 nN PCHIP; 0.9501 cubic), higher R² (0.9841 vs ~0.89), and lower peak-force MAE (0.1426 vs 0.3423–0.4383 nN). However, its uniform-sampled adhesion error (0.4133 nN) is statistically similar to/worse than baselines (0.3954–0.4245 nN): the retract adhesion dip lies between uniform samples and is not faithfully recovered at 5%.
4. **Training-derived importance sampling helps only at the most aggressive fraction.** For PCA at 5%, the importance mask lowers pooled RMSE from 0.3689 to 0.2470 nN and adhesion MAE from 0.4133 to 0.1775 nN, with a small increase in peak-force MAE (0.1426 → 0.1609 nN). It improves curve RMSE versus uniform PCA in every one of the nine files at 5% (e.g., F03 0.734→0.365; F04 0.431→0.329; F08 0.395→0.243 nN). At 10%, importance is worse than uniform for PCA pooled (RMSE 0.2314 vs 0.1820 nN); at 25–50% it is almost never better (0.19%/0.01% of curves).
5. **Importance masks are harmful to local interpolation baselines at high fractions.** Because pivoted QR beyond the PCA rank clusters samples and leaves large unsampled gaps, linear/PCHIP/cubic degrade severely with importance sampling at 25–50% (e.g., cubic 50%: 0.0235 nN uniform → 1.8246 nN importance; adhesion 0.0106 → 0.8120 nN). This is a property of the fixed training-only mask, not a bug; it shows that the benefit of informative sampling is model-dependent.

## 2. Paired comparisons on identical held-out curves
Selected rows from `results/paired_comparisons.csv` (n=73,728 curves each):
| Fraction | Comparison (A vs B) | A better | B better | Interpretation |
|---:|---|---:|---:|---|
| 5% | PCA + uniform vs PCHIP + uniform | 92.15% | 7.85% | PCA wins on most curves at 5% uniform |
| 5% | PCA + importance vs PCA + uniform | 80.32% | 19.68% | Importance improves PCA for 4 in 5 curves |
| 5% | PCA + importance vs PCHIP + importance | 99.65% | 0.35% | |
| 10% | PCA + uniform vs PCHIP + uniform | 75.90% | 24.10% | |
| 10% | PCA + uniform vs cubic + uniform | 39.65% | 60.35% | Mixed; cubic wins majority |
| 10% | PCA + importance vs PCA + uniform | 21.28% | 78.72% | Uniform better at 10% |
| 25% | PCA + uniform vs cubic + uniform | 14.31% | 85.69% | Interpolation better at 25% |
| 25% / 50% | PCA + importance vs PCA + uniform | 0.19% / 0.01% | 99.81% / 99.99% | Importance not useful at high retention |
| 25% / 50% | PCHIP/Cubic + importance vs uniform | 0% | 100% | Clustered mask hurts interpolators |

## 3. Data size vs accuracy (estimated raw payload; int16)
| Samples/curve | Map size | Retained | k | Raw curves (both scans) | Retained payload | Payload reduction | PCA model bytes (selected rank avg) | Reduction incl. PCA model |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 166 | 256×256 | 100% | 166 | 43,515,904 B (43.5 MB) | 43,515,904 B | 0% | 0 | 0% |
| 166 | 256×256 | 50% | 83 | 43.5 MB | 21,757,952 B (21.8 MB) | 50.00% | 11,620 B | 49.97% |
| 166 | 256×256 | 25% | 42 | 43.5 MB | 11,010,048 B (11.0 MB) | 74.70% | 11,456 B | 74.67% |
| 166 | 256×256 | 10% | 17 | 43.5 MB | 4,456,448 B (4.46 MB) | 89.76% | 7,870 B | 89.74% |
| 166 | 256×256 | 5% | 8 | 43.5 MB | 2,097,152 B (2.10 MB) | 95.18% | 4,348 B | 95.17% |
| 300 | 256×256 | 10% | 30 | 78,643,200 B (78.6 MB) | 7,864,320 B | 90.00% | 17,820 B | 89.98% |
| 300 | 256×256 | 5% | 15 | 78.6 MB | 3,932,160 B | 95.00% | 9,810 B | 94.99% |
| 612 | 512×512 | 10% | 61 | 641,728,512 B (641.7 MB) | 63,963,136 B (64.0 MB) | 90.03% | 41,860 B | 90.03% |
| 612 | 512×512 | 5% | 31 | 641.7 MB | 32,505,856 B (32.5 MB) | 94.93% | 34,396 B | 94.93% |

- Compared with the full NHF file sizes (54.9 MB / 90.0 MB / 686.1 MB), retained curve payload at 5% is **3.82% / 4.37% / 4.74%** of the original file respectively. Full table: `results/data_size.csv`.
- **Peak-force vs adhesion trade-off at 5%:** PCA + importance retains 95% fewer curve bytes while keeping mean peak-force MAE at 0.161 nN (~3.0% mean relative error) and adhesion MAE at 0.177 nN (~2.5%); uniform PCA keeps peak MAE 0.143 nN (2.7%) but adhesion MAE 0.413 nN (4.9%).
- **No acquisition-time claim:** this is offline subsampling. Instrument integration/WaveMode controller constraints were not modified or tested.

## 4. Representative failure cases (worst held-out rows at 5% uniform unless stated)
From `results/failure_cases.csv` and Fig. 6:
| Case | Setting | File / direction / fold / pixel | RMSE (nN) | Peak |Δ| (nN) | Adhesion |Δ| (nN) | What failed |
|---|---|---:|---:|---:|---:|---|
| Fig. 6a | PCA + uniform 5% | F03 / Forward / fold 1 / 122331 | 7.032 | 12.941 | 12.978 | Large-amplitude ~10 nN adhesion trough is grossly mis-reconstructed as oscillatory swings; original peak 22.82 vs predicted 9.87 nN, adhesion 12.69 vs 25.66 nN |
| Fig. 6b | PCHIP + uniform 5% | F08 / Backward / fold 2 / 174742 | 2.954 | 1.977 | 0.454 | High-amplitude ~15 nN oscillatory adhesion region; PCHIP smooths it to a broad dip |
| Fig. 6c | PCHIP + uniform 5% | F02 / Backward / fold 3 / 49211 | 1.039 | 0.054 | 2.952 | Global RMSE looks small and peak force is accurate (0.054 nN error), yet the adhesion dip is missed (original 3.78 nN → predicted 0.83 nN) |
| Fig. 6d | Cubic spline + uniform 5% | F01 / Forward / fold 3 / 52472 | 0.955 | 2.758 | 1.195 | Sharp repulsive peak missed entirely between retained samples (peak 3.245 → 0.487 nN) |

Additional worst-case note: PCA + uniform 5% worst adhesion error was 34.93 nN at F07 Forward fold 0 pixel 8 (original adhesion 8.59 nN, predicted 43.52 nN; RMSE 7.02 nN). These rare pixels dominate the upper tail; the pooled mean metrics and the explicit failure figures/tables should be read together.

## 5. Interpretation (bounded by evidence)
- **When is PCA preferable?** At **5% retained** samples (31 points at S=612; 15 at S=300; 8 at S=166): it consistently improves curve and peak-force accuracy over interpolation, and with the training-derived mask it also recovers adhesion magnitude much better. At **≥10% uniform**, cubic spline is at least as good or better overall; PCA's rank truncation sets a floor and its physical-measurement errors at 10% are worse.
- **Does importance-based sampling deliver?** Only in the aggressive regime (5% for PCA; and for small S=166/300 at 10%). It is not a universal drop-in: at 25–50% it degrades both PCA and interpolation, and for interpolation at any fraction ≥10% it is worse than uniform. The mask is training-only; no test leakage.
- **Can we claim "similar or scientifically acceptable" with far fewer points?** With 5% retained + PCA + importance, mean curve nRMSE is 1.64%, peak-force MAE 3.04%, adhesion MAE 2.47%. Whether that is acceptable depends on the downstream measurement tolerance; we report actual errors, not a pass/fail claim. A 10% uniform cubic spline has even lower physical-measurement MAE (peak 1.67%, adhesion 1.65%) at 10% payload. Users optimizing peak vs adhesion accuracy may choose different operating points.

## 6. Actual execution statistics
- Per-file evaluation elapsed sum (first full evaluation, 9 files): **817.9 s** (F01 28.1 s, F02 49.2 s, F03 117.4 s, F04 124.3 s, F05 104.5 s, F06 83.3 s, F07 108.4 s, F08 84.8 s, F09 117.9 s). Cached resume + aggregation took ~170 s in the follow-up figure run. PCA inference was fastest (~0.012–0.026 ms/curve) vs cubic/PCHIP (up to ~0.11 ms/curve at 50%).
