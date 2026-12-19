# MicroRestore — Trust the Fill (Challenge 1.27)

**Uncertainty-aware inpainting of AFM, PFM, KPFM and STEM images with classical estimators that choose and calibrate themselves on each image's own measured pixels.**
Team MicroRestore · Microscopy Hackathon 2026 · Demo: https://microrestore-frontend.vercel.app

## 1. Summary

We return a mean image and a per-pixel standard deviation for all **122 masked images of the five datasets**. All of them were scored on the official server against the hidden ground truth. We use no neural network and never read the missing values: every choice (which filler, how much of it, how wide σ is) is made by hiding measured pixels in the shape of the real mask and checking how well they are predicted.

Official scores, mean over the five datasets (each dataset is first averaged per mask type):

| method | NRMSE ↓ | NMAE ↓ | PSNR ↑ | SSIM ↑ | Pearson ↑ | CRPS ↓ | CalErr ↓ | Cov90 (→ 0.90) | UncErr r ↑ |
|---|---|---|---|---|---|---|---|---|---|
| v1 local interpolation + calibrated σ | 0.061 | 0.046 | 27.99 | 0.689 | 0.747 | 0.0335 | 0.039 | 0.892 | 0.261 |
| v2 structure-aware (AR / Fourier) | 0.057 | 0.043 | 28.44 | 0.698 | 0.778 | 0.0311 | **0.036** | 0.889 | **0.262** |
| v3 + global σ model (discarded) | 0.055 | 0.041 | 29.43 | 0.713 | 0.786 | 0.0302 | 0.047 | 0.882 | 0.253 |
| **v3 final** | **0.055** | **0.041** | **29.43** | **0.713** | **0.786** | **0.0300** | 0.039 | **0.890** | 0.239 |

v3 improves every accuracy and structure metric and CRPS. Its σ is slightly less correlated with the error than v2 (0.239 vs 0.262), and its calibration error is in between v1 and v2.

## 2. Method

**Measured pixels are never changed** (`mean = observed`, `std = 0` where the mask is 0). Means are clipped to the measured range, so no out-of-range features can appear.

**Prior and fillers.** Each image picks its own combination of these, by internal validation:

- **Edge-directed local interpolation** (v1). It follows the lowest-contrast direction, so it does not average across domain walls or grain boundaries. It is blended with 4-axis linear interpolation and local means.
- **Biharmonic fill** (smoothness prior, Δ²u = 0, solved by conjugate gradients). Its weight β ∈ {0, 0.5, 1} against the local fill is chosen per image.
- **Fourier sparsity** (iterative hard thresholding of the 2-D spectrum). Lattices and periodic textures are nearly sparse in frequency, so this continues the STEM lattice and periodic domain patterns inside holes.
- **Early-stopped scans (`cutoff`).** The cutoff is detected when every column or row loses a final contiguous segment, on any side. Candidates are forecast along the slow scan axis:
  - AR(p) per column (Yule–Walker, p = 2–48), also on a history smoothed across the scan, which avoids streaks;
  - a ridge 2-D linear predictor that uses the previous p lines in a ±r column window;
  - a **lattice-translation fill**: the translations under which the measured image repeats are found by masked autocorrelation, and missing pixels are averaged from measured pixels at those translations. This continues atomic lattices without blurring them.

  The candidate that best forecasts the last measured lines (hidden on purpose) is kept, optionally blended with the Fourier extrapolation.

**Why it is physically reasonable.** The local term preserves sharp walls in thin defects (SSIM ≈ 0.95 on `random_lines` and `dropped_pixels`). The Fourier and translation terms continue periodic lattices. AFM/PFM/KPFM rows are scan lines, so the cutoff predictors work along the real scan direction. Nothing is invented beyond what the measured part supports. Where there is no support, the mean relaxes to a smooth estimate and σ grows.

**Uncertainty (σ).**
- Raw σ combines the spread between the fillers, a term that grows with the distance to the nearest measurement, and the disagreement between the Fourier, biharmonic and local fills.
- For `cutoff`, σ is empirical: the forecast RMSE measured at each distance from the last scanned line. Beyond the validated range it grows towards the image standard deviation.
- **Per-image calibration.** The real mask, shifted with wrap-around, is placed over measured pixels, the image is reconstructed, and one scale factor matches the quantiles of |error|/σ to a Gaussian.

We also trained a **global σ model**: a small MLP on 11 local features, fitted by Gaussian NLL with 5-fold cross-validation by image on our local hold-out runs. Out of sample it raised the σ–error correlation from 0.263 to 0.291. On the official server it worsened calibration (CalErr 0.039 → 0.047) and CRPS, because our synthetic hold-out masks do not match the official ones well enough. **It is therefore off in the delivered method** (`--sigma-model` re-enables it for comparison).

## 3. Results per mask type and dataset (official, v3 final)

Mean over the five datasets:

| mask | NRMSE | SSIM | Pearson | CRPS | CalErr | Cov90 | UncErr r |
|---|---|---|---|---|---|---|---|
| random_lines | 0.030 | 0.957 | 0.949 | 0.017 | 0.026 | 0.893 | 0.183 |
| dropped_pixels | 0.033 | 0.948 | 0.920 | 0.018 | 0.017 | 0.900 | 0.222 |
| scan_lines | 0.037 | 0.838 | 0.883 | 0.020 | 0.030 | 0.888 | 0.288 |
| blobs | 0.049 | 0.798 | 0.822 | 0.027 | 0.032 | 0.898 | 0.204 |
| lakes | 0.067 | 0.547 | 0.726 | 0.035 | 0.063 | 0.866 | 0.331 |
| cutoff | 0.113 | 0.193 | 0.414 | 0.064 | 0.063 | 0.893 | 0.208 |

Per dataset:

| dataset | n | NRMSE | SSIM | Pearson | CRPS | CalErr | Cov90 | UncErr r |
|---|---|---|---|---|---|---|---|---|
| afm_height | 21 | 0.027 | 0.836 | 0.912 | 0.014 | 0.055 | 0.888 | 0.354 |
| pfm_amplitude | 21 | 0.057 | 0.677 | 0.778 | 0.031 | 0.044 | 0.891 | 0.291 |
| topography | 51 | 0.043 | 0.740 | 0.846 | 0.023 | 0.046 | 0.884 | 0.293 |
| kpfm | 10 | 0.063 | 0.635 | 0.773 | 0.035 | 0.022 | 0.895 | 0.180 |
| stem | 19 | 0.085 | 0.678 | 0.620 | 0.048 | 0.028 | 0.890 | 0.078 |

## 4. Uncertainty check

Besides the official scores, we validated locally without touching the hidden truth.

**Protocol.** Each of the six mask shapes, at the official missing fractions, is hidden over measured pixels of all 122 images. That gives 714 runs. Errors are normalised by the measured range, and 95 % confidence intervals come from a bootstrap over images. This run used v3 before the translation candidates were added to `cutoff`.

**Baselines (NRMSE, 95 % CI).**

| | nearest | linear | biharmonic | v1 local | v3 |
|---|---|---|---|---|---|
| NRMSE | 0.082 | 0.059 | 0.057 | 0.058 | **0.054** [0.050, 0.059] |

A plain biharmonic fill is almost as good as v1. v3 gains mostly on small holes (0.048 → 0.043) and large regions (0.088 → 0.082).

**σ diagnostics (local).**
- Coverage 50 / 80 / 90 / 95 % = 0.56 / 0.82 / 0.89 / 0.93. The 90 % level is right, but the errors are heavier-tailed than a Gaussian.
- Risk–coverage: keeping only the 10 % of pixels with the lowest σ gives NRMSE 0.035, against 0.055 for all pixels. So σ does rank the pixels by risk.
- Cov90 by distance to the nearest measurement: 0.87 (1 px), 0.89 (2–3), 0.85 (4–15), 0.91 (≥ 16). σ is slightly over-confident at intermediate distances.

**Reliability levels.** From σ / range, each missing pixel is labelled reliable (< 0.04, mean error ≈ 1 %), caution (< 0.12, ≈ 6 %) or unreliable (≈ 11 %). The API returns this map, and the viewer warns when many hidden pixels are unreliable.

## 5. Where it fails

1. **`cutoff` is the hardest case** (NRMSE 0.113, SSIM 0.19). Far from the last scanned line, no predictor knows which grain or domain comes next. The mean relaxes to a smooth estimate (PFM and KPFM SSIM < 0.05). The method knows it is guessing: σ grows with distance and Cov90 stays at 0.89. The translation fill continues the STEM lattice, but the scores barely change.
2. **Large regions (`lakes`).** Domain walls and grain shapes are lost in the centre of big holes (SSIM 0.55). σ is over-confident there (Cov90 0.866, CalErr 0.063): the shifted copies used for calibration are partly cut by existing holes and are easier than the real lake.
3. **The fills are smoother than reality.** In the hidden region, the roughness ratio (reconstruction / truth, 5 × 5 high-pass) is 0.38–0.50, and **0.26 in STEM**. That is the price of returning the mean: the noise and the atomic contrast cannot be predicted pixel by pixel. Samples from a generative model would look sharper but score worse on NRMSE.
4. **STEM σ barely tracks the error inside holes** (UncErr r 0.08), although its scale is right (Cov90 0.89). Most of the STEM error is shot noise.
5. **A Fourier-peak check does not detect the smoothing.** The dominant peaks are recovered at ≈ 1.00 by every method because they come from the measured area.
6. **No deep-learning comparison.** We did not compare with MC-dropout, ensembles or diffusion models.

**What would help next:** a generative prior trained on each image's visible data, to continue grains and domains in `cutoff` and `lakes`. A σ calibration that depends on the distance to the hole edge and on the mask type would fix the over-confidence in `lakes`.

## 6. Reproduce

```bash
cd backend && npm ci
npm test                              # 94 tests
npm run official -- --structured      # reconstruct the 122 images and score them on the official server
npm run official -- --structured --sigma-model --label sigma_model   # the discarded σ-model variant
npm run official:export               # mean.npy / std.npy / PNG panels in ../output/imagenes_oficiales
npm run validate && npm run validate:report    # local protocol of §4
```

No Python is needed: the scoring client calls the Gradio API of the official Hugging Face Space directly and sends only the values at the missing pixels, like `scoring_client.py`. The web app calls the same algorithm through `POST /api/predict`. It shows the masked input, mean, σ, reliability and mask with synchronised zoom, a σ threshold ("trust filter") and the benchmark dashboards.
