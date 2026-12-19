# Trust the Fill: self-calibrated kriging for AFM, PFM, KPFM and STEM inpainting

**Microscopy Hackathon 3, Challenge 1.27** (Uncertainty-Aware Inpainting of AFM, PFM, KPFM and STEM Images) · Sakibul Islam Sazzad

![Examples: measured, our fill, our uncertainty](figures/f1_examples.png)

## Result in one paragraph

Each image teaches its own model. The spatial covariance of an image is measured from its **known pixels only**; it automatically captures the anisotropy of scan lines and the periodicity of the STEM lattice. Kriging with that covariance gives the fill and a per-pixel variance. The variance is then **calibrated without ground truth**: known pixels are hidden with the same mask geometry, filled, and the error-bar scale is chosen so that the stated 50/80/90/95 % intervals hold on them. On the official scoring server (hidden ground truth, all 122 images) this lowers CRPS by **10–41 %** and NRMSE by **6–20 %** against a harmonic-fill baseline on every dataset. The 90 % intervals cover **88–91 %** of the true values, against 77–98 % before. For scans that stopped early, the fill relaxes from the last scanned row towards the image mean at the rate the image itself decorrelates, and the uncertainty grows to match.

![Official scores](figures/f2_scores.png)

**Video (1:28):** [video/mic3_trust_the_fill_video.mp4](video/mic3_trust_the_fill_video.mp4) · narration in [video/narration_script.md](video/narration_script.md)

## Official scores (scoring server, all images, per-mask-type averages)

| Dataset | CRPS baseline → ours | NRMSE baseline → ours | Coverage 90 % | Calibration error | SSIM |
|---|---|---|---|---|---|
| AFM height (21) | 0.0272 → **0.0160** | 0.0366 → **0.0293** | 0.98 → **0.90** | 0.180 → **0.108** | 0.787 → 0.830 |
| PFM amplitude (21) | 0.0368 → **0.0305** | 0.0594 → **0.0561** | 0.91 → 0.88 | 0.166 → **0.076** | 0.660 → 0.676 |
| Topography (51) | 0.0308 → **0.0237** | 0.0488 → **0.0445** | 0.97 → **0.88** | 0.149 → **0.085** | 0.698 → 0.727 |
| KPFM (10) | 0.0369 → **0.0333** | 0.0650 → **0.0613** | 0.94 → **0.88** | 0.085 → **0.039** | 0.621 → 0.643 |
| HAADF-STEM (19) | 0.0579 → **0.0519** | 0.0943 → **0.0883** | 0.77 → **0.91** | 0.197 → **0.038** | 0.656 → 0.668 |

The baseline is a harmonic (Laplace) fill with an error bar that grows with distance to the nearest known pixel. Per-mask-type numbers are in `results/scores_*.json`.

## Method

1. **Trend.** A harmonic fill, smoothed with a 12 px Gaussian, gives a local trend. For STEM a global lattice (the 8 strongest Fourier pairs, least-squares fitted to known pixels) is added, so the lattice continues into missing regions.
2. **Covariance from known pixels.** The residual's autocovariance is computed from observed pairs only (masked FFT), projected to a valid covariance by clipping its power spectrum at zero, and kept to ±24 px. No parametric model is assumed: line-to-line anisotropy and lattice periodicity come out of the data.
3. **Simple kriging.** Each missing pixel is predicted from its 32 nearest known pixels, giving a mean and a kriging variance. A guard falls back to the harmonic fill if a kriging system is ill-conditioned.
4. **Stopped scans (`cutoff`).** The fill relaxes from the last scanned rows to the image mean as μ + ρ(d)(b − μ), with ρ(d) the image's own vertical autocorrelation at depth d. The variance grows as σ²(1 − ρ(d)²) plus the pixel noise, which is the conditional mean and variance of a stationary field.
5. **Calibration without ground truth.** For every image, known pixels are hidden with a shifted copy of its own mask (or the last 30 % of known rows for `cutoff`). The method fills them, and for each dataset and mask type the error-bar scale is chosen to match the stated coverage at 50/80/90/95 %. The same pseudo-tasks choose kriging or harmonic fill per mask type (kriging wins 28 of 30; the two exceptions are PFM and KPFM `cutoff`). Scales come out between 0.3 and 1.5. On STEM the raw kriging variance needs almost no correction (0.94–1.12, 1.46 for `cutoff`).

![Calibration](figures/f3_calibration.png)

## Official error maps

The scoring server returns one map per dataset (rows: mask types; columns: input, ground truth, our mean, |error|, our std, |error|/std). They are in [`figures/server_error_maps/`](figures/server_error_maps), for example [STEM](figures/server_error_maps/stem.png) and [AFM height](figures/server_error_maps/afm_height.png). Full server responses are in `results/server/`.

## Where it fails

* **Large holes and stopped scans:** NRMSE is still 0.05–0.15 for `lakes` and `cutoff`. Beyond the covariance range the fill can only be the trend, and the uncertainty says so (bright regions in the bottom row of the first figure).
* **Sharp edges:** domain walls and grain boundaries inside large holes are blurred; a stationary covariance has no notion of an edge.
* **STEM noise:** neighbouring STEM pixels correlate at only 0.34, so most of each pixel is shot noise that no method can predict (Pearson 0.58). The uncertainty is calibrated (coverage 0.91, calibration error 0.04), but it cannot locate errors that are pure noise (uncertainty–error correlation ≈ 0).
* **Small calibration sets:** KPFM has only one or two images per mask type, so its scale factors rest on few pseudo-tasks.

## Reproduce

```bash
pip install -r requirements.txt
python run_all.py        # fetch masked data, baseline, kriging + calibration, figures, score on the official server (~5 min)
```

`predictions/` holds the exact payloads that were scored (missing pixels only, mean and std per image, as `scoring_client.check` sends them). `results/calibration_final.json` lists the per-mask-type choices and scales. `trust_the_fill.ipynb` shows the results.

## Data and credits

Masked images and scoring: Challenge 1.27 by Aditya Raghavan (UTK), scoring server on Hugging Face; image sources listed in the challenge's Introduction.md (DTMicroscope/Kalinin group, R. Liu, B. Slautin, N. Javanmardi, A. Houston). Ground truth was never downloaded or used. Code: MIT.
