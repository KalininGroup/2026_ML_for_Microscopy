---
title: "AI strain beyond DIC — dense sub-pixel displacement & strain from SEM pairs, with a confidence map"
subtitle: "Microscopy Hackathon 3 · Challenge 1.23 · code: github.com/Jesus-OP/ai-strain-beyond-dic"
geometry: margin=1.5cm
---

**Goal.** Displacement $u,v$ and strain $\varepsilon_{xx},\varepsilon_{yy},\varepsilon_{xy}$ from a reference and a loaded SEM image *before the next image arrives*, with DIC-level accuracy and a per-pixel statement of reliability. Data: two SEM pairs of a Ni superalloy (×2500, 2048×1536, crack forms; ×1000, 3072×2304, pre-crack opens). The natural $\gamma/\gamma'$ microstructure acts as the speckle pattern.

**Method.** (1) *Synthetic pairs with exact ground truth*: procedural $\gamma/\gamma'$ and speckle textures plus crops of the ×2500 reference image. They are warped by translations, rotations, uniaxial and shear strains, Gaussian bumps, sinusoids, shear bands and LEFM (Williams) mode I+II cracks, with exact inverse mapping, 2×2 pixel integration and cubic B-spline sampling. Noise, contrast/gamma, blur, 8-bit quantisation and SEM-like heavy noise and scan-line offsets are added. 12 000 training pairs. (2) *RefineNet*: a 0.8 M-parameter U-Net that sees $I_0$ and $I_n$ warped back with the current estimate. It predicts the residual displacement and a Laplace scale, i.e. a learned dense Gauss–Newton step applied to every pixel at once. It runs 3 iterations from a phase-correlation shift or from pretrained RAFT. We use an ensemble of 3. (3) *Confidence* $=P(|e|<0.1\,\text{px})$, from a logistic calibration of aleatoric $\sigma$, ensemble spread, forward–backward inconsistency, photometric residual and texture. (4) *Baselines*: our own IC-GN subset DIC (ZNCC search, affine shape function, ZNSSD, **cubic B-spline** interpolation), OpenCV Farnebäck/DIS and torchvision RAFT. The same plane-fit strain operator ($5\times5$ grid points, step 8–10 px) is used for every method. (5) *Physics test*: plane-stress FEM fields (scikit-fem) with heterogeneous grains, pores, notches and strain-softening localisation, **never used for training**.

**Results — synthetic (exact ground truth, unseen textures; median RMSE per pair).**

| | DIC (IC-GN) | **RefineNet ×3** | RAFT (pretrained) | DIS | Farnebäck |
|---|---|---|---|---|---|
| displacement, analytic fields (270 pairs) | 0.032 px | **0.022 px** | 0.122 | 0.066 | 0.099 |
| strain, analytic fields | 0.070 % | **0.049 %** | 0.167 | 0.117 | 0.160 |
| displacement, FEM fields (80 pairs, never trained on) | 0.042 px | **0.032 px** | 0.228 | 0.073 | 0.084 |
| strain, FEM fields | 0.093 % | **0.069 %** | 0.364 | 0.149 | 0.148 |
| time per 2048×1536 frame | 264 s CPU / 16 s GPU | **0.55 s** (×1) / 1.6 s (×3) | 1.7 s | 0.6 s | 1.6 s |

DIC is equal or better only on perfectly homogeneous (affine/tension) fields, where its subset shape function is exact. The network wins wherever the field varies within a subset: shear bands 0.029 vs 0.048 px, cracks 0.043 vs 0.099 px, FEM strain localisation 0.086 vs 0.156 px. Pretrained optical flow is 4–6× worse than DIC, so the sub-pixel regime needs domain training. ~480× faster than CPU DIC.

![](../results/figures/accuracy_vs_speed.png){width=48%} ![](../results/figures/uncertainty_examples.png){width=48%}

**Confidence map.** Calibrated on half of the synthetic test set and evaluated on the other half (7.8 M pixels): AUROC 0.98 for "error < 0.1 px", ECE 0.047, sparsification AUSE 0.25 vs 0.35 for DIC's 1 − ZNCC. Cracks and no-correspondence pixels are detected with AUROC 0.97. *Ablation:* the network's own aleatoric σ already carries almost all the information (AUROC 0.983 alone). The ensemble, the forward–backward check and the photometric residual add nothing, so the live pipeline uses a fast calibrator without a backward pass.

**Real SEM pairs (no ground truth).** *×1000:* AI and DIC agree to 0.037 px (0.014 px when compared at equal spatial resolution). The mean confidence is 0.86. Both methods show the crack-tip strain concentration. Both also show ~0.5 % strain stripes aligned with the scan rows and columns (not with the 45° γ′ lattice), which we attribute to SEM scan distortion; this sets the strain noise floor of the data. *×2500:* the image noise is σ = 19 grey levels (SNR ≈ 1.8). DIC needs a pre-filter, and even then its field is rough (0.24 px point to point) and its strain map is dominated by noise (±2.5 %). The AI field is 6× smoother and resolves the crack tip, but it differs from DIC by a 0.08 px bias, and its confidence correctly reports the image as mostly unreliable (mean 0.29). Our first model, trained without SEM-level noise, drifted by 0.8 px on this image. Adding SEM-like noise, scan-line offsets and blur to training fixed it.

![×2500 pair: subset DIC (top) vs AI (bottom), same grid and strain operator. DIC strain is dominated by image noise; the AI resolves the crack-tip concentration.](../results/figures/real_bmp_x2500_fields.png){width=100%}

**Live pipeline.** A folder watcher processes each frame against the reference, using the previous result as the initial guess; an incremental n-vs-(n−1) mode is also available. It writes a dashboard, a virtual extensometer and the low-confidence fraction: 0.24 s for the field and 0.5 s in total per 768² frame. On a synthetic loading series built from the real image, the extensometer tracks the applied strain (0.517 % vs 0.514 %) until a crack opens, and the low-confidence fraction rises from 0.5 % to 3 % as it grows.

**Extras — what worked and what did not.** (+) Cubic B-spline interpolation removes the −0.033 px Keys-bicubic bias of DIC (needed for a fair baseline). (+) A GPU-vectorised IC-GN is 16× faster than on the CPU, so slowness is partly an implementation issue (the network is still 10–30× faster). (+) Specimen-specific fine-tuning on warps of the reference image, which is known before the test: −9 % error. (+) A coarse-to-fine pyramid removes the need for RAFT initialisation. (−) A confidence-triggered fallback to DIC brings no gain and is worse at cracks, because DIC fails there too. (−) Self-supervised test-time adaptation on the measured pair is harmful (2× worse). (−) Like DIC, the network smears crack jumps: cracks are flagged, not measured.

**Limitations.** Only two real pairs and no real ground truth. Robustness to new imaging conditions must be checked per microscope; the confidence map is the safeguard. Timings are for our implementations on an RTX 3060.

