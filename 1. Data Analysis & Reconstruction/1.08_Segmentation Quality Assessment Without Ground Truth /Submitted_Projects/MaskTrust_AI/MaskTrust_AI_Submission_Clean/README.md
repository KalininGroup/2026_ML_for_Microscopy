# MaskTrust AI
### Ground-truth-free selection of microscopy segmentation candidates at inference

ML for Microscopy Hackathon 3 | Challenge 1.8

## Scientific question
When several segmentation algorithms produce different masks for an SEM image, can a learned ranking model select a reliable mask without an expert reference at inference time?

## Method
For each candidate, extract native-resolution image boundary alignment, local intensity and contrast, morphology, connected components, class contacts and optional agreement with other candidate masks. Train CatBoost pairwise ranking models using expert labels only for training and evaluation. The image-and-geometry model uses 65 features; the combined model uses 71. CPU execution is sufficient.

## Results: leave-one-batch-out evaluation
169 SEM images, seven data batches, 676 candidate masks in experiment 1.

### Experiment 1 — identify expert-proofread mask from four candidates

| Method | Exact top-1 | Mean foreground macro Dice |
|---|---:|---:|
| Random (expected) | 25.00% | 0.9603 |
| Training slot prior | 34.91% | 0.9671 |
| Consensus | 27.22% | 0.9857 |
| Random Forest | 82.25% | 0.9964 |
| Image + geometry ranker | 69.23% | 0.9916 |
| CatBoost ranker | **83.43%** | 0.9951 |
| Dice regressor | 46.15% | 0.9903 |

![Four-candidate benchmark](figures/02_top1_benchmark.png)

### Experiment 2 — select the best of three AI masks without access to expert mask
The expert-proofread mask is excluded from the candidates and agreement features are recomputed. Its Dice against each AI mask supplies training targets and offline evaluation only. Seven held-out batches, 507 AI candidate masks, same 169 images. This is an exploratory extension, not an external test.

| Method | Exact best selected | Mean foreground macro Dice | Mean Dice regret |
|---|---:|---:|---:|
| Random (expected) | 33.33% | 0.9470 | 0.035191 |
| Consensus | 55.03% | 0.9512 | 0.031020 |
| Image + geometry ranker | **76.33%** | 0.9761 | 0.006142 |
| Combined three-mask ranker | 70.41% | **0.9789** | **0.003246** |
| Oracle (unavailable at inference) | 100% | 0.9822 | 0 |

The image + geometry ranker selects the exact best AI mask in 129/169 images. The combined ranker reduces mean Dice regret (oracle Dice minus selected Dice) by 90.78% relative to expected random choice. These two models optimize different practical outcomes; neither should be represented as universally superior.

![Independent reference regret](figures/08_three_candidate_regret.png)

![Independent reference top-1](figures/09_three_candidate_top1.png)

## Reproduce
1. Open `MaskTrust_AI_Hackathon_executed.ipynb` in Google Colab, CPU runtime.
2. Obtain the official `data.zip` from the dataset page below, place it in Google Drive MyDrive, and run the notebook. The notebook verifies the checksum. It embeds the official CSV metadata.
3. Upload `MaskTrust_AI_Final_Validation.py` to `/content/` in the same runtime.
4. Run `%run -i /content/MaskTrust_AI_Final_Validation.py` to reproduce experiment 2 and export results.
5. The `results/` folder contains the recorded out-of-fold predictions, feature tables and summaries; `figures/` contains the recorded plots.

## Run inference on three new masks
Install dependencies: `pip install -r requirements.txt`.

From the repository root:
```bash
python predict_three.py --image image.tif --masks a.tif b.tif c.tif
```
Use `--variant combined` to select the agreement-inclusive model; `--output ranked.csv` saves scores. Inputs must be aligned grayscale SEM images and integer-valued masks with class IDs 0–4, using the same class semantics as the benchmark (background, GIS, lamella, cracks/holes, vacuum). Highest rank score is preferred. Scores are uncalibrated; they are not probabilities or estimates of absolute Dice. Three-mask checkpoints were refit on all 169 labeled development images from the saved three-candidate features with the recorded hyperparameters; these refits are not validation results. The inference wrapper was smoke-tested on synthetic images for feature compatibility and model loading, not externally validated.

## Limitations
- The seven batches are not confirmed independent specimens. The organizer's external evaluation set has not been tested.
- Experiment 2 uses the same development images as experiment 1; it is a separate inference scenario, not an independent dataset.
- High Dice is partly due to strong candidate masks: conventional consensus already achieves 0.9857 in experiment 1. Exact expert selection and mask overlap are distinct outcomes.
- Retrospective confidence–coverage results are descriptive and do not establish calibrated uncertainty or prospective guarantees.
- No claims are made about other instruments, new modalities or new segmentation models without further tests.

## Dataset attribution
Berger & Darrow (2026), official challenge dataset, https://doi.org/10.5281/zenodo.24786597 (CC BY 4.0 as recorded in the original results report). Official archive not included. The supplied figures derive from this dataset. Confirm attribution, sharing terms and all contributor credits before public submission.

## Repository contents
- `MaskTrust_AI_Hackathon_executed.ipynb`: executed original experiment.
- `MaskTrust_AI_Final_Validation.py`: three-candidate experiment.
- `predict_three.py`: standalone inference.
- `models/`: saved CatBoost models and feature schemas.
- `results/`: out-of-fold evidence and run metadata.
- `figures/`: benchmark figures.
