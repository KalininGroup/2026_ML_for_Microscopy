# Sub-diffraction photoluminescence from correlated AFM

MIC Hackathon 3 — Challenge 1.5, *Sub-Diffraction Photoluminescence Prediction*
(challenge owner: Rajiv Giridharagopal, UW).

Author: Sakibul Islam Sazzad

## What this does

Diffraction-limited PL maps of a wrinkled halide perovskite film (0.5 µm pixels) are
registered onto correlated AFM data (topography, trEFM, KPFM; 0.16 µm pixels). The PL is then
reconstructed at AFM resolution, with a per-pixel uncertainty.

The method is a physics-constrained inverse problem rather than an image-to-image network:

1. **Registration.** The raw 90×90 PL image is template-matched against PSF-blurred topography.
   The search covers flip, rotation, scale and PSF width.
   Result: flip + 275° rotation, scale 1.00, NCC 0.754. The best opposite-flip solution scores 0.54.
2. **Forward operator F.** Each measured PL pixel is modelled as a Gaussian PSF ⊗ 0.5 µm box,
   integrated over the registered AFM grid. The fitted PSF is σ = 0.60 µm (FWHM 1.4 µm).
   This is wider than the optical limit, which is consistent with carrier diffusion adding to
   the optical blur.
3. **Bayesian reconstruction.** True PL on the AFM grid, `X = Φβ + U s`, where
   - Φ holds standardised AFM features: topography, curvature, slope, trEFM `tfp` and `shift`,
     and KPFM potential and phase;
   - `s` is a smooth Gaussian-process residual;
   - the observations are `y = F X + noise`.

   With Gaussian priors, the posterior mean and per-pixel s.d. are exact. Hyperparameters are
   set by marginal likelihood.
4. **Validation.**
   - Spatial block cross-validation: held-out 2.5 µm blocks are predicted *through F*.
   - Calibration curves for the uncertainty.
   - Synthetic recovery tests with known high-resolution truth.
   - PSF-width sensitivity check.
   - Time-resolved PL lifetimes at the six tabulated sites.

## Key results

| Model (block CV on held-out PL pixels) | R² | RMSE (counts) | 1σ / 2σ coverage |
|---|---|---|---|
| M0 GP-only deconvolution (no AFM) | 0.41 | 83.7 | 0.72 / 0.97 |
| M1 topo + tfp + shift | 0.55 | 72.8 | 0.72 / 0.98 |
| M2 all AFM features | 0.62 | 66.9 | 0.63 / 0.94 |
| **M3 all features + GP residual** | **0.71** | **58.4** | **0.72 / 0.97** |
| M4 M3 + trEFM transient maps | 0.71 | 58.0 | 0.73 / 0.97 |
| M5 trEFM transient maps only + GP | 0.46 | 79.6 | 0.67 / 0.95 |

- **Robustness (`s12`).**
  - Nested CV re-chooses hyperparameters inside each training fold. It gives the same R² = 0.711 and coverage 0.72 / 0.97, so the reported CV does not leak.
  - We perturb the registration by ±0.25 µm (half a PL pixel) in x or y, by ±1° rotation, or by a PSF of 0.45 / 0.75 µm. Held-out R² stays at 0.68–0.72, and the reconstructed map correlates ≥ 0.91 with the reference.
  - Holding out whole 5 µm strips (4-fold) gives R² = 0.59 with coverage 0.67 / 0.96.
- **Synthetic truth (in-model).**
  - M3 recovers detail below the PSF scale with r = 0.98; M0 reaches 0.53.
  - High-resolution RMSE is 30 counts for M3 and 104 for M0.
  - Coverage is calibrated at 0.66 / 0.96.
- **Synthetic truth with 0.3 µm texture absent from every AFM channel.**
  - RMSE is 44 counts (M0: 106).
  - Intervals become over-confident (1σ coverage 0.45).
  - Conclusion: the uncertainty is conditional on the PL–AFM relation holding below the
    diffraction limit.
- **PSF sensitivity.** The reconstructed structure is stable (r ≥ 0.97 for σ = 0.45–0.75 µm),
  but contrast amplitude scales with the assumed PSF.
- **Physics.**
  - PL is brightest on wrinkle ridges: +97 counts per s.d. of height, +50 per s.d. of curvature.
  - PL is higher where the trEFM response is faster (tfp: −26).
  - KPFM potential, including its dark spots, carries no PL information.
- **trEFM transients (per pixel, from the 1.3 GB `instfreq.npy`).**
  - Light on gives a fast photo-charging dip (median depth 7.3 Hz, at 12.8 µs).
  - The dip is followed by a slow stretched-exponential recovery (τ ≈ 300 µs, β ≈ 0.95; median fit R² 0.98).
  - Dip depth and β track PL even after height is removed (partial r = 0.28 each).
  - τ_slow, the ion-related part, is spatially uniform and unrelated to PL (partial r = 0.01).
  - Adding the transient maps to M3 does not improve held-out PL (R² 0.711 → 0.714; marginal likelihood slightly worse), so M3 stays the final model.
- **TRPL.**
  - Using the files' own time column (0.256 ns bins), all six sites give stretched-exponential
    ⟨τ⟩ = 11–14 ns with β ≈ 0.43.
  - The helper notebook's `linspace(0, 2500, ...)` axis is 5.6× too coarse, which is why it
    reports ~70 ns.
  - The ridge brightening is therefore not explained by a lifetime difference at these sites
    (n = 6, each spot diffraction-limited).
- **Interpretation.** Lifetimes are uniform (TRPL), and so is the slow ion-related recovery. Ridges show deeper photo-charging dips. Together these suggest ridge brightening comes from more carrier generation or out-coupling rather than slower recombination. This rests on correlations, with n = 6 TRPL sites.
- **Provided ROI.** `PL_brightness_ROI.npy` matches this registration best after a shift of
  2 rows and 1 column (about 1 µm, 0.5 µm).

## Video

[2-minute narrated walkthrough](video/mic3_subdiffraction_pl_video.mp4) (mp4). Frames come from `scripts/v01_frames.py`. The voiceover is synthetic (Kokoro TTS, `scripts/v02_narrate.py`).

## Run

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute subdiffraction_pl.ipynb   # ~5 min on 2 CPU cores
```

Or run `scripts/s01_*.py` … `scripts/s09_*.py` in order from the repository root.
The scripts are flat (no functions), and all settings are at the top of each file.

## Outputs (`outputs/`, 64×128 AFM grid, 20×10 µm)

- `registered_PL_on_AFM_grid.npy` and `registered_PL_pixels_um.csv`: measured PL in AFM coordinates.
- `subdiffraction_PL_mean.npy` and `subdiffraction_PL_sd.npy`: M3 reconstruction and 1σ uncertainty.
- `topography_flattened_m.npy`.

## Timeline (disclosure)

The challenges were posted on the Miro board on Dec 14, 2026; the hackathon officially launched Dec 15, 10:00 AM EST.
Work on this entry started after the challenge was posted and before the official launch:

* **Before launch (Dec 14, 11:37 PM – Dec 15, 12:15 AM EST):** registration, forward operator, reconstruction (M0–M3), first figures, first video, per-pixel trEFM transient analysis (commits `d2237c3` – `e777fee`).
* **After launch (Dec 15, 12:28 PM EST onward):** robustness study (nested CV, registration/PSF perturbations, strip extrapolation), updated video and write-up (commits `a97b7b5`, `9537c26` and later).

No work on this problem predates the challenge release. The full commit history is public.

## Data

`data/` holds the small files from Zenodo
[10.5281/zenodo.24968106](https://doi.org/10.5281/zenodo.24968106).
The data are by Giridharagopal, Breshears and Ginger, licensed CC BY 4.0, and are associated with
Breshears *et al.*, ACS Nano 19, 27395 (2025), doi:10.1021/acsnano.5c05425.

`instfreq.npy` (1.3 GB) and `wrinkle705_00.h5` (14 GB) are not included. To redo the transient analysis, download `instfreq.npy` into `data/` and run `scripts/p00_bin_instfreq.py`. It writes a 144 MB binned copy that `s10` reads. Without it, the notebook uses the saved `results/trefm_transient_maps.npz`.

## Limitations

- The per-pixel trEFM transients add little to PL prediction beyond `tfp` and topography.
- Sub-diffraction detail comes from AFM channels. PL structure with no AFM signature is not
  recoverable, and the error bars do not cover it.
- The PSF is a single isotropic Gaussian. Carrier diffusion is folded into its width rather than
  modelled explicitly.
- The PL–AFM relation is linear and spatially uniform.
