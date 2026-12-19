# Trust the Fill

**Challenge 1.27 · Uncertainty-Aware Inpainting of AFM, PFM, KPFM and STEM Images**

3rd Machine Learning for Microscopy Hackathon · TU Group 15

A dropped pixel often has neighbors on every side. When a scan stops early, there are no measurements beyond the last line. How well can we reconstruct what is missing, and how reliable are our estimates?

Our solution, **DLBlend**, returns two 256 × 256 maps in the original units. The **mean** fills the gaps and preserves every measurement. The **standard deviation** estimates uncertainty at each missing pixel.

## Two key contributions

1. **An ensemble that adapts to the gap.** We fit a different mix of three neural networks and a classical ensemble for each gap pattern. For dropped pixels, the classical ensemble gets **61%** of the weight. For stopped scans, **62%** goes to LaMa, which draws on patterns across the image.
2. **Extra microscopy data for pretraining.** With only 122 challenge images, we assembled a [pool of 5,236 images and crops](REPRODUCE.md#rebuild-the-neural-checkpoints) to make deep learning practical. For each architecture, we pretrained one network on MoS₂ and BaSnO₃ AFM for scanning probe microscopy and another on Warwick STEM and our simulated graphene for STEM. We then fine-tuned both on the challenge training folds.

[Two-page report](Trust-the-Fill.pdf) · [Reproduction guide](REPRODUCE.md) · [Challenge description][challenge]

## Official results on the original gaps

The challenge server scored our frozen five-rotation export on 122 images. It averages the six mask types equally within each dataset. Our final row gives each dataset equal weight.

| Dataset | Images | NRMSE ↓ | SSIM ↑ | CRPS ↓ | Calibration error ↓ | 90% coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AFM height | 21 | 0.024221 | 0.8485 | 0.013909 | 0.1733 | 93.48% |
| AFM topography | 51 | 0.041070 | 0.7479 | 0.023198 | 0.1396 | 93.44% |
| PFM amplitude | 21 | 0.054530 | 0.6968 | 0.032783 | 0.1624 | 91.22% |
| KPFM potential | 10 | 0.060303 | 0.6446 | 0.033199 | 0.0611 | 90.00% |
| HAADF-STEM | 19 | 0.081961 | 0.6969 | 0.049187 | 0.1313 | 89.87% |
| **Average** | 122 | 0.052417 | 0.7270 | 0.030455 | 0.1335 | 91.60% |

Normalized root mean square error (NRMSE) averaged **5.24% of the image range**. The nominal 90% intervals covered **91.60%** on average. A near-target average can hide large differences between groups. Across the three STEM images with small round holes, coverage was only 73.9%.

## How DLBlend works

![Four parallel reconstructions feed a mask-specific blend. Pooled validation errors calibrate a separate standard deviation map.](assets/dlblend.svg)

All branches see the same visible measurements and mask. The neural models use separate parameters for scanning probe microscopy and STEM.

| Branch | How it fills a gap |
| --- | --- |
| [LaMa](examples/lama.py) | Fast Fourier convolutions use context across the image, including regions far from a large hole. |
| [Residual U-Net](examples/resunet.py) | A ResNet-34 encoder and decoder learn a correction to row and column interpolation. For stopped scans the starting value is the visible median. The mask and distance to observations are inputs. |
| [Conditional diffusion](examples/diffusion.py) | A denoising U-Net conditions on the visible image and mask. We average eight samples, each generated in 50 DDIM steps. |
| [Self-Weighted Classical Ensemble](examples/strongweight.py) | For each image, we temporarily hide up to two sets of measured pixels using the same mask type as the gap. Errors on these pixels determine how much weight to give harmonic interpolation, biharmonic interpolation, non-local means and, for STEM only, a Fourier method. We restore the hidden measurements before filling the original gaps. |

**Blending.** In each rotation, the calibration fold provides one common set of four nonnegative weights that sum to one. We then fit one set per mask type, minimizing relative NRMSE with a penalty for departing from the common weights. The outer weights depend only on the mask type. For example, dropped pixels give the classical branch a 60.7% share in both AFM and STEM. Within that share, the classical methods adapt to the individual image.

**Training.** Before microscopy pretraining, we initialized LaMa from big-LaMa (Places2), the residual U-Net encoder from ImageNet and diffusion from random weights. In each rotation, we fine-tuned the three models on three training folds for 4,000, 1,000 and 5,000 steps respectively. During training we drew fresh masks, flipped images horizontally and sampled crops where size allowed. We used vertical flips only on images without an existing cutoff and quarter turns only for STEM without a cutoff. Only newly hidden measurements contributed to the loss.

**Uncertainty.** In each rotation, we use the calibration fold for both blending and uncertainty. We estimate typical errors by dataset, mask type and distance to a visible pixel. We divide residuals by the visible range, compute root mean square errors in distance bins and restore the image scale at inference. Bins with fewer than two groups use broader estimates. The standard deviation estimates spread. It cannot tell us the actual error or whether a structure is real.

## Local validation

Each of 122 images received six types of additional masks, with five draws per type. We scored only the newly hidden measurements. We averaged draws within images, then images within each dataset–mask pair, giving all 30 pairs equal weight. Each image served in the validation fold once.

| Gap pattern | NRMSE ↓ | SSIM ↑ | Normalized CRPS ↓ | 90% coverage |
| --- | ---: | ---: | ---: | ---: |
| Dropped pixels | 0.0291 | 0.9532 | 0.0192 | 90.06% |
| Random lines | 0.0363 | 0.9241 | 0.0224 | 90.04% |
| Small round holes | 0.0413 | 0.8037 | 0.0252 | 89.63% |
| Missing scan lines | 0.0422 | 0.8281 | 0.0255 | 89.03% |
| Large irregular gaps | 0.0620 | 0.5488 | 0.0361 | 87.01% |
| Scan cutoff | 0.1112 | 0.2037 | 0.0647 | 85.38% |
| **Overall** | **0.053684** | **0.7103** | **0.032172** | **88.52%** |

**Reconstruction.** NRMSE and Gaussian continuous ranked probability score (CRPS) use the measured range before additional masking. Structural similarity (SSIM) requires known reference windows and was available for 2,803 of the 3,660 cases.

![PFM amplitude test. DLBlend combines a classical ensemble, diffusion, a residual U-Net and LaMa. The outputs are the reconstruction and the estimated standard deviation.](assets/pfm-example.png)

*Local PFM example from [Challenge 1.27][challenge]. The thin lines were already missing. We hid the large patches to test the reconstruction. For this gap type, LaMa contributes 79% in the first rotation and 74% in the final blend across five rotations. Brighter colors in the lower map indicate greater estimated uncertainty.*

**Reliability.** Intervals of mean ± 1.645 standard deviations covered 88.52% on average. KPFM coverage ranged from 70.7% at scan cutoffs to 99.8% for dropped pixels. Mean absolute calibration error was **0.1571** across nominal levels of 50%, 80%, 90% and 95%. We take absolute deviations within cases, so wide and narrow intervals cannot cancel each other out in this metric.

**Limits.** These exploratory results describe individual rotations. We compared training lengths and blending choices on validation data. The 19 STEM tiles come from just two frames, so folds may share a frame. Visible pixels across all 19 tiles informed the spacing and noise ranges in our graphene simulation. That step used information from across the local splits.

**Final export.** We averaged each network’s predictions and each mask’s weight vector separately over five rotations, then blended the three network means with the classical ensemble’s reconstruction. We calibrated the exported standard deviations on pooled validation errors from individual rotations. This averaged export has no independent local score.

**Outlook.** The four outer weights stay fixed across each image. We would like to test whether edges and texture in nearby measurements can guide the choice of weights within a single gap.

## Scientific baseline

We tested [Reddy and Kalinin’s (2026) M01 Kalman filter][paper] with Rauch–Tung–Striebel smoothing using the [authors’ code][m01]. We supplied the known mask as a binary quality map and scaled intensities using visible pixels. We ran this scanning probe method on all 122 images, including 19 STEM tiles. Two local holdout draws per image gave **NRMSE 0.1014** and **Pearson correlation 0.639**. The original uncertainty estimates yielded **normalized CRPS 0.1006**. Each draw followed the image’s original mask type. DLBlend used different test masks, so these results provide context only.

## Run locally

The [reproduction guide](REPRODUCE.md) covers the [organizers’ client][client], data, training, calibration and export. For a CPU setup on Linux with Python 3.14, start with

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-eval.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements-neural.txt
python -m pytest -q
python -m trustfill --help
```

Each of the 15 fine-tuned checkpoint files (three architectures × five rotations) holds both the scanning probe and STEM networks. We exclude these files, measurements and prediction archives. Retraining produces a new instance of the method. Exact replay requires the original artifacts and a matching numerical environment.

## Sources and credits

- [Challenge 1.27][challenge] by Aditya Raghavan (UTK) and [starter client][client], Kalinin Group.
- [Suvorov et al., *Resolution-robust Large Mask Inpainting with Fourier Convolutions*](https://arxiv.org/abs/2109.07161) and [LaMa implementation](https://github.com/advimman/lama/tree/786f5936b27fb3dacd2b1ad799e4de968ea697e7).
- [TorchVision ResNet-34](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet34.html) and [Song et al., *Denoising Diffusion Implicit Models*](https://arxiv.org/abs/2010.02502).
- [Surya Prakash Reddy and Sergei V. Kalinin, *Physics-Informed Sequential Reconstruction of Scanning Probe Microscopy Images with Calibrated Uncertainty* (2026)][paper] and [reference implementation][m01].
- Zenodo datasets from [Moses and Reinhart (MoS₂)](https://zenodo.org/records/8432222), [Parker et al. (BaSnO₃)](https://zenodo.org/records/23348710) and [Ede (Warwick STEM)](https://zenodo.org/records/3689490).

**TU Group 15 · TU Wien**

Tobias Ponesch, Philipp Sepin, Jan-Hill Arganda, Leonie Greber

Our team began this project at the hackathon on 15 December 2026.

**License** · Our code uses the [MIT license](LICENSE). The adapted LaMa generator retains its [Apache 2.0 license](licenses/Apache-2.0.txt). External data and pretrained weights remain subject to their own terms.

[paper]: https://arxiv.org/abs/2609.10638
[m01]: https://github.com/SergeiVKalinin/spm-reconstruction
[challenge]: https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.27_Trust%20the%20Fill%20-%20Uncertainty-Aware%20Inpainting%20of%20AFM,%20PFM,%20KPFM%20and%20STEM%20Images/1.27_README.md
[client]: https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.27_Trust%20the%20Fill%20-%20Uncertainty-Aware%20Inpainting%20of%20AFM,%20PFM,%20KPFM%20and%20STEM%20Images/scoring_client.py
