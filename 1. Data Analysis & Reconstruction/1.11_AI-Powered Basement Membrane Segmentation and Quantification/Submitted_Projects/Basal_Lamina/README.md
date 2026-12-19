# AI-Based Segmentation and Quantification of the Basal Lamina in Human Lung TEM Images

**ML for Microscopy Hackathon 3, University of Connecticut, December 15–17, 2026**

Challenge: *AI-Powered Basement Membrane Segmentation and Quantification* (Charité – Universitätsmedizin Berlin)

Team: **Meleksu (Angel) Top** (Data Science & Engineering) and **Fatemeh Abdoltajedini** (Biomedical Engineering), University of Connecticut

📄 [Summary](https://docs.google.com/document/d/1GZHaLW-NbLRm-8Uo7kUQGqbM2oXmpDsbbQgAEJ8_VAE/edit?usp=sharing)

🎬 [Video](https://youtu.be/3wXR2huTNDk)

---

## In short

A break in the basement membrane marks the transition from carcinoma in situ to invasive carcinoma, but assessing it in electron micrographs is slow. We built a proof-of-concept pipeline that segments the basal lamina in TEM images of the human lung and measures its **thickness**, **continuity** and **interruptions**.

| What | Result |
|---|---|
| Segmentation (U-Net vs darkness threshold) | Mean cross-validated Dice **0.34 ± 0.17** vs **0.03**; U-Net better on **all 9** annotated images |
| Test images 38 / 46 | Dice **0.28 / 0.37** (baseline 0.008 / 0.12) |
| Thickness | Median per image **62–94 nm** (all 46 images); model = expert in **7 of 9** images, within one pixel in the other two |
| Gap classifier, synthetic test (67 cuts) | **97%** of artificial breaks called "interrupted", **91%** of intact gaps called "continues" |
| Tile-edge fix (overlapping tiles, same model) | Gaps **596 → 341**, gaps on tile edges **39% → 9%** (chance level) |
| Candidate breaks left for an expert | **596 gaps → 20** candidate interruptions (all 46 images, same model) |
| Transfer to SBF-SEM | Fails (Dice 0.02 on the one annotated slice) |

---

## Data

The data were provided by the challenge organisers (Charité Berlin) and are **not included in this repository**. To run the notebooks, put these files in a Google Drive folder named `BM_hackathon`:

- `TEM_TIF_files.zip`: 46 TEM images `Os80_IIb_01.TIF` … `Os80_IIb_46.TIF` (2048 × 2099 px, 8-bit, 15.61 nm/px; the bottom 51 rows are an info bar and are cropped), and 9 expert masks `Os80_IIb_XX_Basallamina.tif` (images 05, 11, 17, 26, 28, 38, 39, 44, 46; one file is spelled `Basallmina`)
- `SBFSEM_TIF_Files.zip`: serial block-face SEM slices (7 nm/px), used only for the transfer test (A7)

The expert masks are RGB images with a semi-transparent red brush stroke (~150 nm wide); the mask is read as `R − G > 25`. The stroke marks **where** the membrane is, not its thickness.

---

## Repository contents

```
notebooks/
  TrackA_model_Angel.ipynb          U-Net segmentation, tests, transfer, cross-validation, gap classifier, tile fix
  TrackB_measurement_Fatemeh.ipynb  thickness, continuity and gap measurements
summary/
  Summary_FINAL.pdf                 two-page summary submitted to the hackathon
figures/                            figures used in the summary and video
results/                            CSV outputs of the notebooks
```

---

## How to run

1. Put the two data zips in `My Drive/BM_hackathon` (see **Data**).
2. Open a notebook in Google Colab and choose **Runtime → Change runtime type → T4 GPU** (training and A10 are slow on CPU).
3. Always run **SETUP** (mounts Drive, unzips the data) and **HELPERS** first, then the cells you need, in order.

### Track A: the model (`TrackA_model_Angel.ipynb`)

| Cell | What it does | Main outputs |
|---|---|---|
| A1 | Baseline: darkest 15% of pixels after a Gaussian blur | Dice of the baseline |
| A2 | Cuts 256 × 256 training tiles from 7 masked images (all except test images 38 and 46) | training tiles |
| A3 | Trains a U-Net (ResNet-18 encoder, ImageNet weights, 1 input channel, Dice loss, Adam lr 1e-3, batch 8, random flips, 30 epochs) | `unet_bm.pt` |
| A3b | Reloads the saved model after a disconnect | |
| A4 / A4b | Tests on images 38 and 46 (threshold 0.5); pixel Dice and centreline recall / precision / F1 (5 px tolerance) | `results/model_scores.csv`, `results/line_scores.csv` |
| A5 | Saves a model mask for all 46 images | `pred_masks/Os80_IIb_XX_pred.png` |
| Final figures | Redraws the test-image figures from `pred_masks` | `figures/final_unet_vs_expert_38.png`, `…_46.png` |
| Summary figure | Four-panel zoom of test image 38 (TEM, expert, baseline, U-Net) | `figures/summary_fig1_image38.png` |
| A7 | Transfer test on SBF-SEM (rescaled to TEM pixel size, histogram-matched) | `results/sbfsem_scores.csv` |
| A8 | 3-fold cross-validation over the 9 annotated images (folds [5, 26, 39], [11, 28, 44], [17, 38, 46]) | `results/cv_scores.csv`, `figures/cv_dice_per_image.png` |
| A9 | **Gap classifier**: for each candidate break, compares the darkness inside the gap with the painted membrane just outside both ends (score ≥ 0.3 = band continues); validated on the 4 expert-mask gaps and on 67 synthetic cuts | `results/gap_synthetic_test.csv`, `results/gap_model_masks.csv`, `figures/gap_classifier_examples.png` |
| A10 | **Tile-edge fix**: predicts with overlapping tiles (256 px, step 128, centre-weighted average), same model, no retraining; reruns the gap analysis | `pred_masks_overlap/`, `results/tile_fix_dice.csv`, `results/tile_fix_gaps.csv`, `figures/tile_fix_38.png`, `…_46.png` |
| A10b | **Same-model check**: gaps of the A10 model with plain (side-by-side) tiles, so that A10 is compared with the same model | `results/tile_fix_gaps_plain_samemodel.csv` |

⚠️ A4 and A5 overwrite their outputs. Do not rerun them if you want to keep the masks used in the summary.

### Track B: measurements (`TrackB_measurement_Fatemeh.ipynb`)

| Cell | What it does |
|---|---|
| B1 | Measurement functions. **Thickness:** at every 10th centreline point, a 25 px brightness profile perpendicular to the membrane is read from the raw image; the contiguous dark dip nearest the centre, below the halfway value, is the membrane (× 15.61 nm). **Continuity:** pieces per 10 µm. **Candidate breaks:** piece ends closer than 600 nm |
| B2 | Shows one brightness profile, to check the thickness method by eye |
| B3 | Measures the 9 expert masks (reference) |
| B4 | Marks candidate breaks for review by eye |
| B5 | Measures the model masks for all 46 images and compares them with the expert masks |
| B6 | Figures for the summary and video |

Outputs: `results/expert_measurements.csv`, `results/model_measurements_all46.csv`, thickness figures.

---

## A note on versions (please read before comparing numbers)

We retrained the U-Net several times during the hackathon, and each A4 run overwrote the same files:

- The **test-image Dice values in the summary (0.28 / 0.37)**, the `pred_masks/` folder used by Track B, and the `final_unet_vs_expert_*.png` figures come from the **first 30-epoch model**. Its weights were overwritten.
- `unet_bm.pt`, `results/model_scores.csv` and `results/line_scores.csv` belong to a **later 30-epoch run with the same settings** (Dice 0.18 / 0.24). A7 (SBF-SEM), A10 and A10b use this later model. A8 (cross-validation) trains its own model for each fold.
- A9's gap counts on the model masks (1177 gaps, 111 candidate interruptions) come from `pred_masks`, i.e. the first model. The tile-fix comparison (596 → 341 gaps) uses the later model for both plain and overlapping tiles (A10b vs A10), so it is a same-model comparison.
- The first model was about twice as fragmented as the later one (1177 vs 596 gaps with plain tiles).

That two runs with identical settings differ this much is consistent with the wide spread in cross-validation (0.02–0.57). Next time we would fix the random seed and save every run under its own name.

---

## Limitations

- 9 annotated images from one specimen; Dice varies widely between images and training runs.
- Thickness is read at 15.6 nm/px (±16 nm per reading), so we report medians; model–expert agreement shows both masks lie on the same dark band and is not independent validation.
- Model masks remain more fragmented than expert masks, so continuity is reported from expert masks.
- The gap classifier was tested only on synthetic breaks, with its threshold chosen on the same test.
- The TEM-trained model does not transfer to SBF-SEM.

## Next steps

More annotated images, including tissue with confirmed invasion; validating the gap classifier on confirmed breaks and across neighbouring SBF-SEM slices (3D); measuring lamina rara and lamina densa separately; SBF-SEM-specific training.

---

## Attributions

- **Data:** Charité – Universitätsmedizin Berlin, provided for the ML for Microscopy Hackathon 3 challenge.
- **Pretrained weights:** ResNet-18 encoder with ImageNet weights, via [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).
- **Libraries:** PyTorch, segmentation_models_pytorch, scikit-image, OpenCV, SciPy, NumPy, pandas, tifffile, Matplotlib.
- **Literature value:** ~200 nm thickness for the fused alveolar basement membrane (review, PMC12490876); 20–100 nm for the lamina densa (textbook range).
- **AI assistance:** we used Claude (Anthropic) to help write and debug code and to edit the text of the summary and this README. All analysis choices, runs and results were checked by the team.

No work was done before the official start of the hackathon.
