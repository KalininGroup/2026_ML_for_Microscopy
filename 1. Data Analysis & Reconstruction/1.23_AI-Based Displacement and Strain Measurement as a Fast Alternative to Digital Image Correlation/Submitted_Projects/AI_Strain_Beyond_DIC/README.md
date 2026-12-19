# ai-strain-beyond-dic

**AI-based displacement and strain measurement as a fast alternative to Digital Image Correlation (DIC)**
Microscopy Hackathon 3 - challenge 1.23 (Saarland University: Niegisch, Schäfer, Motz, Luksch).

> A small residual-refinement CNN ("RefineNet", 0.8 M parameters), trained only on synthetic image
> pairs with exactly known deformation, measures dense sub-pixel displacement and strain fields from
> SEM image pairs **with the accuracy of a carefully implemented subset DIC (IC-GN) and a calibrated
> per-pixel confidence map**, in a fraction of a second per frame on a consumer GPU.
> It is *better* than DIC where deformation is heterogeneous (cracks, shear bands, localisation) and
> *worse* than DIC on homogeneous fields. We also show that a large part of the "DIC is too slow"
> problem is implementation, not method: our GPU-vectorised IC-GN is itself quasi-online.

## Key results

| | Classical subset DIC (ours, IC-GN) | **RefineNet x3 (AI)** | RAFT pretrained | DIS |
|---|---|---|---|---|
| Displacement error, synthetic held-out (270 pairs), median RMSE | 0.032 px | **0.022 px** | 0.122 px | 0.066 px |
| Strain error, same operator | 0.070 % | **0.049 %** | 0.167 % | 0.117 % |
| Displacement error, **FEM fields never seen in training** (80 pairs) | 0.042 px | **0.032 px** | 0.228 px | 0.073 px |
| Strain error, FEM | 0.093 % | **0.069 %** | 0.364 % | 0.149 % |
| Time per 2048x1536 frame | 264 s (CPU) / 16 s (GPU) | **0.55 s** (x1) / 1.6 s (x3 + sigma) | 1.7 s | 0.6 s |
| Per-pixel confidence (AUROC for error < 0.1 px) | 1 - ZNCC: AUSE 0.35 | **AUROC 0.98, ECE 0.05, AUSE 0.25** | - | - |

RTX 3060 (12 GB) and an 8-thread AMD Ryzen CPU. The DIC timing is our own vectorised implementation (29 452 points,
subset 41 px, step 10 px); commercial codes differ.  **The AI is ~480x faster than CPU DIC and more accurate on everything except
perfectly homogeneous fields, where DIC is equal or slightly better.**


## What is in here

| Component | File | Notes |
|---|---|---|
| Synthetic pair generator | `src/aidic/synth.py` | procedural gamma/gamma' textures, random speckle and crops of the real SEM reference; translation, rotation, tension, shear, affine, Gaussian bumps, sinusoids, shear bands, LEFM (Williams) cracks; noise, contrast/gamma, blur, 8-bit; exact inverse warping with 2x2 pixel integration and cubic B-splines |
| Physics-based test fields | `src/aidic/fem.py` | 2-D plane-stress FEM (scikit-fem): heterogeneous grains, pores, notches, strain-softening localisation. **Never used for training** - a test of generalisation to physically realistic fields |
| Classical DIC reference | `src/aidic/dic.py` | integer ZNCC search + IC-GN (affine shape function, ZNSSD, cubic B-spline interpolation), vectorised over all subsets in PyTorch (CPU and GPU) |
| Optical-flow baselines | `src/aidic/flow.py` | OpenCV Farnebäck and DIS, torchvision RAFT-large (pretrained, tiled) |
| AI model | `src/aidic/net.py` | RefineNet: U-Net that sees the reference and the back-warped current image and predicts a residual displacement and a Laplace scale; applied iteratively (a learned dense Gauss-Newton step); ensemble of 3 |
| Strain | `src/aidic/strain.py` | identical masked plane-fit (virtual strain gauge) for every method; principal and von Mises equivalent strain |
| Uncertainty | `src/aidic/uncertainty.py` | aleatoric sigma, ensemble spread, forward-backward inconsistency, photometric residual, texture; logistic calibration to **confidence = P(error < 0.1 px)**; sparsification / AUSE |
| Extras | `src/aidic/tta.py`, `scripts/live_pipeline.py`, `scripts/hybrid_eval.py`, `scripts/specimen_eval.py` | self-supervised test-time adaptation, quasi-online pipeline with virtual extensometer, confidence-triggered fallback to IC-GN, specimen-specific fine-tuning |

Literature review (55 verified references): [`docs/literature.md`](docs/literature.md).
Two-page summary: [`docs/summary.pdf`](docs/summary.pdf). Slides: [`docs/slides.pdf`](docs/slides.pdf). Video script: [`docs/video_script.md`](docs/video_script.md).

## Method in one paragraph

DIC tracks subsets with an iterative Gauss-Newton optimisation per measurement point. RefineNet does
the same job for *every pixel at once*: given the reference image and the current image warped back
with the current displacement estimate (cubic B-spline interpolation), a small U-Net predicts the
remaining displacement and its uncertainty. Three iterations from a global phase-correlation shift
(or from a pretrained RAFT estimate when displacements are large) converge to sub-pixel accuracy.
The network never sees a real displacement field: it is trained on 12 000 synthetic 128x128 pairs whose
textures come from procedural gamma/gamma' microstructures, random speckle and crops of one real SEM
reference image, warped with known analytic fields. Strains are computed with the same plane-fit
operator for all methods, so differences come only from the displacement estimate.

## Reproduce

```bash
conda create -n aidic python=3.11 && conda activate aidic
pip install -r requirements.txt          # torch with CUDA recommended
# put the challenge images in data/raw_download/AI_DIC/ (download link in the challenge README)
bash scripts/run_all.sh                  # ~3 h on an RTX 3060
```

Individual steps: `scripts/gen_synth.py`, `scripts/train.py`, `scripts/benchmark_synth.py`,
`scripts/uncertainty_eval.py`, `scripts/run_real.py`, `scripts/timing.py`, `scripts/live_pipeline.py`,
`scripts/make_figures.py`, `scripts/make_real_figures.py`, `scripts/build_docs.py`.
Trained weights are not committed (they are re-created by `run_all.sh`; ~3 MB each).

## Results in detail

All numbers are produced by the scripts in `scripts/` and stored in `results/tables/`; figures in `results/figures/`.

### 1. Synthetic benchmark (held-out textures, exact ground truth)
![](results/figures/synth_disp_by_kind.png)
![](results/figures/synth_strain_by_kind.png)

* Test textures are crops of the x1000 reference image (never used in training) plus new procedural seeds.
* DIC wins only on uniform **tension** (0.021 vs 0.022 px) and **affine** (0.020 vs 0.021 px) fields: a subset with an
  affine shape function is the exact model there. Everywhere the field varies inside a subset (Gaussian bumps, sinusoids,
  shear bands, cracks) the dense network is clearly better, e.g. band 0.029 vs 0.048 px, crack (outside the 3 px jump
  zone) 0.043 vs 0.099 px.
* **Pretrained optical flow is not enough:** RAFT trained on movies is 4-6x worse than DIC; DIS and Farnebäck 2-3x worse.
  Sub-pixel accuracy needs domain-specific training.
* Inside the 3 px band around a crack no method measures the jump (errors 0.5-0.9 px). It must be **detected**, not measured (see 3).

### 2. Physics test: FEM fields never seen in training
![](results/figures/fem_disp_by_kind.png)

Plane-stress FEM fields (scikit-fem) with heterogeneous grains, pores, notches and strain-softening localisation, rendered
on unseen textures. RefineNet x3 0.032 px vs DIC 0.042 px; the largest gain is in strain localisation (0.086 vs 0.156 px),
where a 41 px subset cannot follow a narrow band. This was suggested by a teammate (FEM/FEBio). FEBio itself does not fit
the task, because it is a forward solver. We used FEM instead to create physically realistic ground truth.

### 3. Where not to trust the result
![](results/figures/uncertainty_validation.png)
![](results/figures/uncertainty_examples.png)

* Confidence = P(error < 0.1 px), logistic calibration on half of the synthetic test set, evaluated on the other half
  (7.8 M pixels): **AUROC 0.981, ECE 0.047**; sparsification AUSE 0.255 vs 0.351 for DIC's own 1 - ZNCC.
* Crack / no-correspondence pixels are detected with **AUROC 0.97**.
* Honest ablation: the network's own aleatoric sigma alone already gives AUROC 0.983. Ensemble spread (0.90),
  forward-backward inconsistency (0.92) and photometric residual (0.66) add nothing on top of it. A *fast* calibrator without
  a backward pass (used in the live pipeline) is as good (0.982).

### 4. Real SEM pairs (no ground truth)
![](results/figures/real_tif_x1000_fields.png)
![](results/figures/real_bmp_x2500_fields.png)

| pair | image noise (grey levels) | median AI-DIC (px) | after smoothing both | point-to-point roughness DIC / AI (px) | mean AI confidence |
|---|---|---|---|---|---|
| x1000 TIF (3072x2094) | 4.4 | 0.037 | **0.014** | 0.040 / 0.025 | 0.86 |
| x2500 BMP (2048x1536) | **19.1** (SNR ~ 1.8) | 0.33 | 0.16 (bias 0.08) | **0.24** / 0.04 | **0.29** |

* **x1000 pair:** AI and DIC agree to 0.014 px once both are compared at the same spatial resolution. Both show the opening
  crack and the strain concentration at its tip. Both also show **~0.5 % strain stripes aligned with the scan rows and
  columns**, not with the 45 deg gamma' lattice. We read these as SEM scan distortions. They set the strain noise floor
  of this data set, and neither DIC nor AI removes them.
* **x2500 pair:** the image is extremely noisy. A noise-adaptive Gaussian pre-filter (sigma 1.5 px, applied to every method
  when the Immerkaer noise estimate exceeds 8 grey levels) is needed for DIC to reach ZNCC 0.95. Even then the DIC field is
  rough at 0.24 px from point to point, and its strain map is noise (+-2.5 %). The AI field is 6x smoother and its strain map
  shows the crack-tip concentration clearly. However the two fields differ by a 0.08 px bias, and the network's confidence
  correctly reports that this image is mostly unreliable at the 0.1 px level (mean 0.29). **Our first model (trained without
  SEM-level noise) drifted by 0.8 px on this image; adding SEM-like heavy noise, scan-line offsets and blur to training fixed it.**
* Pixel size: 0.0362 um/px for x1000 (measured from the 10 um scale bar = 276 px); about 0.0217 um/px estimated for x2500.

### 5. Speed and the live pipeline
![](results/figures/accuracy_vs_speed.png)
![](results/figures/live_reference_summary.png)

`scripts/live_pipeline.py` watches a folder and evaluates each new frame against the reference. It uses the previous
result as the initial guess and can also run incrementally (n vs n-1, with composition). It writes a dashboard PNG and a CSV
row with a virtual extensometer, mean strains, the 99th percentile of the von Mises strain and the fraction of low-confidence
pixels. The demo series is built from the real x2500 reference with a growing crack. Each 768x768 frame takes 0.24 s for the
field and 0.5 s including strain and confidence. The extensometer tracks the applied strain exactly until the crack opens
(0.517 % vs 0.514 % at frame 3). The low-confidence fraction rises from 0.5 % to 3 % as the crack grows. The incremental
mode accumulates error (0.092 vs 0.065 px RMSE at the last frame), as expected.

### 6. Extras and what did *not* work
| idea | result |
|---|---|
| Cubic B-spline instead of Keys bicubic interpolation in DIC | systematic bias at 0.25 px shift: **-0.033 px -> < 0.001 px**. Classical DIC needs this to be a fair baseline |
| GPU-vectorised IC-GN | 16 s instead of 264 s per frame (16x). Part of "DIC is slow" is implementation, but the network is still another 10-30x faster |
| Specimen-specific fine-tuning (8 min on warps of the *reference image*, which is known before the test) | -8.8 % error on that texture, -5 % to +1 % on others: **small but real gain** |
| Coarse-to-fine pyramid (half resolution, then full) | removes the need for RAFT initialisation on large/noisy displacements (real x2500: 0.31 px vs 0.49 px from DIC with global init); synthetic accuracy similar (0.021 vs 0.020 px) |
| Confidence-triggered fallback to IC-GN where confidence < 0.5 | **no gain, and worse at cracks** (0.094 vs 0.045 px): low-confidence regions are exactly where DIC fails too |
| Self-supervised test-time adaptation on the measured pair (photometric loss) | **harmful**: errors 2.0-2.4x larger after 4 s of adaptation. It overfits the noise |
| Pretrained RAFT as a measurement | 4-6x worse than DIC; useful only as an initial guess |

### 7. Limitations
* Only two real pairs and no real ground truth; the real-data comparison is against DIC and GT-free diagnostics.
* Cracks are flagged, not measured: like DIC, the network smears a displacement jump over a few pixels.
* The noise level of the x2500 image was outside the first training range. Robustness to unseen imaging conditions must be
  checked per microscope. The confidence map is the safeguard.
* Timings are for our implementations and hardware; the network runs at ~0.55 s per 3-Mpx frame (single model) and is not
  yet optimised (no TensorRT, no half-resolution output).


## License

MIT (code). The challenge images belong to Saarland University and are not redistributed here.
