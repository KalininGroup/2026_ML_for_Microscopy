# Fill the Gaps: Probabilistic Microscopy Inpainting

Submission for challenge **1.2 Fill the Gaps: Probabilistic Microscopy Inpainting and Scan Prediction**.

We reconstruct the missing lines and regions of SICM topography scans of living cells. Measured pixels are never changed, every method reports the official starter-kit metrics on the missing pixels only, and the main method gives a calibrated per-pixel uncertainty map. A closed-loop scan planner uses the frame-to-frame change and this uncertainty to predict which scan lines can be skipped in the next frame (notebook `11`).

## Main method

**Learned fusion of directional interpolation and a fine-tuned Big-LaMa, with calibrated uncertainty** (`notebooks/05_fusion_big_lama_main_method.ipynb`).

1. **Directional interpolation** fills each gap from its own row and column. It is almost exact on thin gaps such as missing lines and pixel runs.
2. **Big-LaMa**, the official pretrained LaMa (Fast Fourier Convolutions, so every layer sees the whole image), is fine-tuned on the SICM training images. It fills large holes with plausible structure.
3. A tiny **fusion network** (about 21k parameters, no downsampling) picks a per-pixel weight between the two and adds a small bounded correction. The weight map can be read directly: it shows where the method relies on the measured neighbours and where it relies on learned structure.
4. **Texture-aware training:** L1 plus a gradient loss and a log power-spectrum loss. This keeps realistic SICM surface texture instead of a blurred average.
5. **Uncertainty from measured-pixel dropout:** the whole pipeline is rerun with a random 10% of the measured pixels hidden, and the spread of these reruns gives the raw uncertainty. A per-pattern scale is fitted on separate `calibration` masks and cross-fitted over the held-out sequences, so every reported calibration number comes from a scale that never saw that cell or session.

**Why the texture-loss variant is the main method:** the challenge scores physical plausibility alongside pixel accuracy. Compared with the same fusion trained with plain L1, the texture losses cut the spectrum error by 24% (0.111 → 0.084) and cost 0.35 dB of PSNR. If only pixel accuracy mattered, the L1 variant would be the better choice. Both are reported below and in notebook `10`.

## Results at a glance

All numbers are means over the 83 held-out validation images x 5 fixed `evaluation` masks (415 pairs). They are computed by the official `evaluate.compute_metrics` on the missing pixels only. Every number can be traced to the per-pair table `results/<method>/validation_metrics_per_image.csv`, which is included in this submission.

**Accuracy and physical plausibility (overall)**

| Method | PSNR ↑ | SSIM ↑ | MSE ↓ | Pearson ↑ | spectrum error ↓ | distribution distance ↓ | gradient Pearson ↑ |
|---|---|---|---|---|---|---|---|
| Interpolation (baseline) | 37.14 | 0.980 | 0.00049 | 0.982 | 0.135 | 0.0026 | 0.845 |
| LaMa from scratch | 34.87 | 0.963 | 0.00062 | 0.978 | 0.101 | 0.0059 | 0.796 |
| Fusion (LaMa) | 37.31 | 0.982 | 0.00045 | 0.983 | 0.137 | 0.0023 | 0.848 |
| Blind-spot (stacked) | 30.85 | 0.927 | 0.00150 | 0.944 | – | – | – |
| Blind-spot (U-Net) | 33.14 | 0.965 | 0.00079 | 0.971 | – | – | – |
| Big-LaMa fine-tuned, L1 | 37.90 | 0.979 | 0.00033 | 0.987 | 0.097 | 0.0026 | 0.861 |
| Big-LaMa fine-tuned, texture loss | 37.25 | 0.975 | 0.00037 | 0.985 | **0.053** | 0.0030 | 0.842 |
| Fusion (Big-LaMa), L1 | **38.34** | **0.988** | **0.00031** | **0.988** | 0.111 | **0.0016** | **0.868** |
| **Fusion (Big-LaMa), texture loss: main method** | 37.99 | 0.984 | 0.00034 | 0.987 | 0.084 | 0.0022 | 0.858 |

The blind-spot runs predate the plausibility metrics, so those columns are empty for them.

**Effect of the skipping pattern (PSNR in dB)**

| Pattern (missing share) | Interpolation | Big-LaMa, texture | Fusion (Big-LaMa), L1 | Main method |
|---|---|---|---|---|
| `pixel_dropouts` (~9%) | 39.41 | 39.55 | 40.02 | 39.98 |
| `afm_scan` (~17%) | 39.02 | 38.75 | 39.65 | 39.40 |
| `stem_mixed` (~22%, large holes) | 32.84 | 36.30 | 36.76 | 36.38 |
| `random_rows_30_percent` (30%) | 38.02 | 37.53 | 38.57 | 38.28 |
| `regular_rows_keep_every_fourth` (75%, fewest lines) | 36.41 | 34.11 | **36.69** | 35.92 |

The learned methods gain the most on large holes: on `stem_mixed`, the main method is 3.5 dB above interpolation. On the fewest-lines pattern, where only every fourth line is scanned, only the L1 fusion beats the interpolation.

**Uncertainty calibration and generalisation** (calibration scale always fitted on the other three held-out sequences)

| | `coverage_90` (ideal 0.90) | uncertainty vs error Pearson ↑ |
|---|---|---|
| Main method, all pairs | 0.890 | 0.614 |
| Main method, worst / best held-out sequence | 0.870 / 0.921 | 0.608 / 0.643 |
| Main method, per pattern | 0.842 (fewest lines) to 0.907 | 0.564 to 0.678 |
| Big-LaMa alone, all pairs | 0.887 | 0.594 |

**Next-frame scan prediction** (notebook `11` with the main method's reconstruction pipeline; closed loop on the 4 held-out sequences, 75 planned frames per policy and budget; every frame planned only from the policy's own previous reconstructions)

| Rows scanned | Uncertainty-driven (adaptive) | Change-driven (adaptive) | Regular rows | Random rows |
|---|---|---|---|---|
| 25% | **38.81 dB** / 0.967 | 37.88 dB / 0.965 | 38.52 dB / **0.982** | 36.47 dB / 0.974 |
| 50% | **44.08 dB** / 0.986 | 42.53 dB / 0.984 | 42.06 dB / **0.992** | 40.34 dB / 0.989 |
| 75% | **53.87 dB** / **0.997** | 49.44 dB / 0.994 | 46.27 dB / 0.996 | 44.93 dB / 0.996 |

Whole-frame PSNR / whole-frame SSIM, so every policy is scored on the same pixels.

- **Which rows to skip:** the row uncertainty of the reconstruction pipeline is the better signal. Tuning on training sequences gave the change term weight 0 (`alpha = 1`), so the tuned `combined` policy is the uncertainty-driven policy. In `11` it appears twice, as `combined` and `uncertainty`, differing only in their random dropout seeds. Choosing rows by uncertainty beats regular rows on whole-frame PSNR at every budget, by 0.3 dB at 25%, 2.0 dB at 50% and 7.6 dB at 75%.
- **Trade-off:** the adaptive policy measures densely where the cell is uncertain and skips quiet regions in large blocks, which are covered only by an every-8th-row backbone. That gives the PSNR gain on the flat background. However, cell structures inside those blocks are reconstructed with larger errors (`scan_prediction/policies_example_frame.png`), so regular rows keep a higher whole-frame SSIM at 25% and 50%. On the unseen-cell sequence at 50%, regular rows are also slightly ahead on PSNR (41.38 vs 41.17 dB; `scan_prediction/full_psnr_by_sequence.csv`).

**Where to look in `results/`**

| Scoring area | Files |
|---|---|
| Accuracy on the masked pixels | `<method>/validation_metrics_per_image.csv`, `<method>/qualitative_*.png` |
| Uncertainty calibration | `fusion_big_lama/uncertainty_reliability.png`, `fusion_big_lama/uncertainty_by_sequence.csv`, `fusion_big_lama/uncertainty_scales.csv`, and the same files in `big_lama/`; the uncertainty panels in `fusion_big_lama/qualitative_*.png` |
| Generalisation to unseen data | `*/uncertainty_by_sequence.csv` (one row per held-out cell or session), `big_lamas_uncertainty_comparison/*_by_sequence.csv` |
| Physical plausibility (texture) | `big_lamas_uncertainty_comparison/spectrum_error_by_pattern.csv`, `distribution_distance_by_pattern.csv`, `metrics_by_pattern.png` |
| Skipping pattern study | `big_lamas_uncertainty_comparison/psnr_by_pattern.csv`, `ssim_by_pattern.csv`, `coverage_90_by_pattern.csv` |
| Next-frame scan prediction, fewest scanned lines | `scan_prediction/quality_against_rows_scanned.png`, `full_psnr_by_budget.csv`, `metrics_at_middle_budget.csv`, `full_psnr_by_sequence.csv`, `quality_over_time.png`, `row_scores_example.png`, `policies_example_frame.png`, `alpha_tuning.csv` |
| Training behaviour | `<method>/training_history.csv`, `<method>/training_history.png` |

## Contents

```
submission/
├── README.md
├── notebooks/                              Colab notebooks (the solution), numbered in run order
│   ├── 01_interpolation_baseline.ipynb          baseline, no training
│   ├── 02_lama_from_scratch.ipynb               LaMa (FFC) trained from scratch
│   ├── 03_fusion_interpolation_lama.ipynb       learned fusion of 01 + 02
│   ├── 04_big_lama_finetuned_uncertainty.ipynb  pretrained Big-LaMa fine-tuned, texture losses, calibrated uncertainty
│   ├── 05_fusion_big_lama_main_method.ipynb     MAIN METHOD: learned fusion of 01 + 04, calibrated uncertainty
│   ├── 06_blind_spot_stacked.ipynb              alternative model family: blind-spot CNN (stacked)
│   ├── 07_blind_spot_unet.ipynb                 alternative model family: blind-spot U-Net
│   ├── 08_comparison_all_methods.ipynb          all 7 methods, quantitative + qualitative
│   ├── 09_comparison_lama_family.ipynb          interpolation + the 4 LaMa-based methods
│   ├── 10_ablation_texture_loss_uncertainty.ipynb  L1 vs texture losses, and uncertainty of 04 vs 05
│   └── 11_next_frame_scan_prediction.ipynb      which lines to skip in the next frame (change + uncertainty)
├── results/                                saved results of our final runs (tables, figures, example reconstructions;
│   │                                       model weights left out). Same layout the notebooks write to
│   ├── interpolation/, lama/, fusion/           notebooks 01-03
│   ├── big_lama/, fusion_big_lama/              notebooks 04-05 with texture losses (incl. uncertainty)
│   ├── big_lama_l1/, fusion_big_lama_l1/        notebooks 04-05 with plain L1 (ablation inputs for 10)
│   ├── blind_spot_stacked/, blind_spot_unet/    notebooks 06-07
│   ├── big_lamas_uncertainty_comparison/        notebook 10
│   └── scan_prediction/                         notebook 11
├── blind_spot_inpainting/                  TensorFlow/Keras package used by notebooks 06 and 07
│                                           (blind-spot layers, network builders, image loading, masking, losses)
├── starter_kit/scar.py, evaluate.py        official masking tool and metrics, unmodified copies
└── splits/train_validation_split.json      frozen sequence-level train/validation split
```

## How to reproduce

1. Upload the contents of this folder to Google Drive as `MyDrive/ml_microscopy_core/`.
2. Add the challenge dataset archive `Images.zip` to that folder. It is not redistributed here.
3. Open the notebooks in Colab: GPU runtime for 02-07 and 11, CPU for 01, 08, 09 and 10. Run them in this order:
   - `01`
   - `02`, then `03` (it loads the LaMa weights)
   - `04`, then `05` (it loads the fine-tuned Big-LaMa)
   - `06` and `07`, at any time
   - `08` and `09` last (they only read the saved outputs)
   - `10` needs a second run of `04` and `05` with the texture weights set to 0. The steps are in the notebook's first cell.
   - `11` after `05`: it loads the weights of the main pipeline (`results/big_lama/`, `results/fusion_big_lama/`). Model weights are not included in `results/`.

**Quick look without training:** `results/` already holds the per-pair metrics and example reconstructions of every method. After step 2, the comparison notebooks `08`, `09` and `10` run directly on a CPU runtime in a few minutes and regenerate all cross-method tables and figures from these files.

Every notebook mounts Drive, checks that its inputs exist, and writes its tables, figures and weights to `ml_microscopy_core/results/<method>/`. Each run clears that folder first, so it always holds the latest run. Rerunning a method notebook therefore replaces the included results for that method. Notebook 04 downloads the pretrained Big-LaMa (TorchScript export from the IOPaint project, MD5-checked) once per session. Setting `FILL_THE_GAPS_QUICK_RUN = "1"` in a setup cell runs a tiny end-to-end check in a few minutes.

## Evaluation protocol (identical in every notebook)

- **Data:** 589 SICM topography images in 5 families, normalised to `[0, 1]`.
- **Generalisation:** the split is made at the **sequence** level, because consecutive frames are near-duplicates. It is frozen in `splits/` and fingerprint-checked on every run. The 4 validation sequences (83 images) are never trained on. They include a cell and an image size (256x256, 16-bit) that occur nowhere in training.
- **Masks:** from the official `scar.py`, one fixed mask per (image, pattern, purpose), seeded with `crc32`. The masks are split into three disjoint purposes:
  - `checkpoint_selection`: picks the best epoch
  - `calibration`: fits the uncertainty scales
  - `evaluation`: gives the reported numbers, and nothing else
- **Mask patterns (study of how the skipping pattern affects reconstruction):**

  | Pattern | What is missing | Missing share |
  |---|---|---|
  | `random_rows_30_percent` | 30% of the scan lines at random | 30% |
  | `regular_rows_keep_every_fourth` | only every fourth line is scanned (4x faster) | 75% |
  | `pixel_dropouts` | runs of 8-14 pixels on half of the lines | ~9% |
  | `afm_scan` | 10% random lines plus 15 thick horizontal scars | ~17% |
  | `stem_mixed` | lakes, blobs and thick lines in mixed directions | ~22% |

- **Metrics:** official `evaluate.compute_metrics`, on the missing pixels only.
  - Accuracy: MSE, PSNR, SSIM, Pearson, MAE
  - Physical plausibility: `spectrum_error`, `distribution_distance`, `gradient_Pearson`
  - Uncertainty calibration: `uncertainty_vs_error_Pearson`, `coverage_90`
- **Fidelity:** every final reconstruction is `M * measured + (1 - M) * prediction`, which is checked in the sanity cells and again in the comparison notebooks.
- **Same training rule for every trained model:** model selection by PSNR on the `checkpoint_selection` masks, learning rate halved on plateau, early stopping, best weights restored.

## Where each challenge requirement is addressed

| Requirement | Where |
|---|---|
| Reconstruct the masked regions | all method notebooks, main method in `05` |
| Predict which lines can be skipped in the next frame, from previous frames and uncertainty | `11`: row scores from frame-to-frame change and pipeline uncertainty, closed-loop policies compared with regular and random rows on the held-out sequences |
| Per-pixel confidence map, proven with MSE/PSNR/SSIM/correlation on the missing pixels | `04`, `05`: calibrated uncertainty maps, `coverage_90`, `uncertainty_vs_error_Pearson`, reliability figures, per held-out sequence; compared in `10` |
| Effect of the skipping pattern and the amount skipped | the five patterns above, compared per method in `08`, `09` and `10` (table in "Results at a glance"); adaptive vs regular vs random rows at 25%, 50% and 75% of rows scanned in `11` |
| Best reconstruction from the fewest scanned lines | `regular_rows_keep_every_fourth` (only 25% of the lines scanned), per method in `08` (table in "Results at a glance"); whole-frame quality against the fraction of rows scanned in `11` |
| Physical plausibility (realistic SPM texture) | texture losses in `04`, `05` (ablated against plain L1 in `10`), and the plausibility metrics in every notebook |
| Generalisation to unseen data | frozen sequence-level split, unseen cell and image size, calibration scored per held-out sequence |

## Scope and limitations

- **Data modality:** only SICM/SPM data was available, so all results are on SICM. `stem_mixed` is a starter-kit mask recipe applied to SICM images, not STEM data. Lattice-preserving STEM constraints were not evaluated.
- **Next-frame line skipping (`11`):** whole scan lines only (no partial lines), and the first two frames of every sequence are scanned fully to start the loop. It uses the main method's texture-loss pipeline (the plain-L1 pipeline can be selected with two paths in its setup cell). The adaptive policy trades SSIM for PSNR, as reported above.
- **Amount skipped:** in `01`-`10` the skipped share varies across the five patterns (about 9% to 75%), without a sweep within a single pattern. `11` sweeps 25%, 50% and 75% of rows scanned for each row policy.

## Credits

- `starter_kit/scar.py` and `starter_kit/evaluate.py`: challenge starter kit, unmodified.
- LaMa / Big-LaMa: Suvorov et al., *Resolution-robust Large Mask Inpainting with Fourier Convolutions*, WACV 2022 ([arXiv:2109.07161](https://arxiv.org/abs/2109.07161)). The TorchScript export of the pretrained weights comes from the IOPaint (lama-cleaner) project.
