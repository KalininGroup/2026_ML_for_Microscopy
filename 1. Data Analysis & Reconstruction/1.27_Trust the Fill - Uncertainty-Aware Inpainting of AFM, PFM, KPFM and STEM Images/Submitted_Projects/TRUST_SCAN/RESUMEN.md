# TRUST-SCAN: uncertainty-aware inpainting of AFM, PFM, KPFM and STEM images

Challenge 1.27 "Trust the Fill" · Machine Learning for Microscopy Hackathon 3 · Code: https://github.com/BrendaCali/trust-scan

## 1. Goal
Scanning microscopes lose data: skipped lines, scans stopped early, tip changes, dirt. We fill the missing pixels and give a per-pixel uncertainty (std) that can be trusted, then test whether that uncertainty can decide which scan lines are worth measuring again.

## 2. Method
**Mean image.** Four fast classical fillers (linear scattered-data interpolation, multi-scale normalized convolution, column interpolation, biharmonic inpainting) are combined with non-negative weights. Weights are fitted by non-negative least squares, separately for every dataset and every mask type.

**Uncertainty.** The std at a missing pixel is a non-negative combination of: distance to the nearest known pixel, local gradient of the filled image (edges, domain walls), disagreement between the four fillers, and distance x gradient. Coefficients are fitted to the absolute error, then one scale factor k per (dataset, mask type) is chosen to minimize the Gaussian CRPS.

**Training without ground truth.** The scoring server keeps the clean images, so all fitting uses synthetic holes of the six mask types (same missing fractions as the real ones) cut into pixels that are known. Nothing is fitted on the server's hidden data.

## 3. Results (official scoring server, all images of each dataset)
| Dataset | n | NRMSE | SSIM | CRPS | Calib. error | Coverage 90% | Unc.-error corr. |
|---|---|---|---|---|---|---|---|
| AFM height | 21 | 0.026 | 0.84 | 0.014 | 0.144 | 0.89 | 0.40 |
| PFM amplitude | 21 | 0.060 | 0.67 | 0.033 | 0.102 | 0.88 | 0.32 |
| AFM topography | 51 | 0.045 | 0.72 | 0.024 | 0.120 | 0.87 | 0.28 |
| KPFM | 10 | 0.065 | 0.62 | 0.036 | 0.084 | 0.85 | 0.16 |
| HAADF-STEM | 19 | 0.091 | 0.66 | 0.053 | 0.097 | 0.87 | 0.08 |

Coverage at 90% is close to the ideal 0.90 on all five datasets. Fill accuracy is very high for skipped lines, random lines and dropped pixels, and low for stopped scans.

## 4. Uncertainty-guided rescanning
We simulate a fast scan in which every second line is skipped, then ask which of the missing lines to measure again with a limited budget. Three strategies are compared at equal budget: the lines with the highest total uncertainty, evenly spaced lines, and random lines. The error is measured on the gaps that remain, on pixels whose true value is known (6 images per dataset, a single pass, fast fillers only).

At a 20% budget, choosing lines by uncertainty lowers the NRMSE compared with evenly spaced lines by about 10% on AFM topography (0.0280 vs 0.0312), 6% on AFM height, 5% on PFM amplitude and 4% on KPFM. On HAADF-STEM there is no clear benefit (-1%). On AFM topography, re-measuring 10% of the lines chosen by uncertainty (NRMSE 0.0297) already beats evenly spaced lines at a 50% budget (0.0311). Figure: out/rescan_curves.png.

This is a small simulation and a first test, not a full benchmark.

## 5. Where it fails
- **Stopped scans (`cutoff`)** have no nearby data: NRMSE 0.09-0.15 and SSIM below 0.45 everywhere. The uncertainty is large there, which is the desired behavior, but the fill itself is poor.
- **Large regions and blobs in STEM** break the atomic lattice; a smooth filler cannot rebuild a periodic structure. A lattice prior was planned and not built.
- **Uncertainty ranking is weak on KPFM and STEM** (correlation 0.16 and 0.08), so the std says little about where the error is largest there.
- **Calibration error stays at 0.08-0.14.** One scale factor fixes the 90% level but cannot reshape the error distribution at 50-95%.
- **Physical plausibility is not measured.** The fills are smooth interpolations; sharp domain walls and grain shapes are not enforced.

## 6. Reproducibility and disclosure
All code, parameters and result files are in the repository (MIT). Data and scoring use the official client of the challenge. No work existed before the hackathon. The code was written with the assistance of Claude (Anthropic), a coding assistant, during the event. External code and data are credited to the challenge organizers (Kalinin Group, University of Tennessee).
