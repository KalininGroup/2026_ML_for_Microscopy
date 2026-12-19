# Briefing: phase segmentation of DP800 steel

Every track starts from this page and nothing else: the researcher (B1) and the agents (B2, B3). Your own history (your logbook, what you read) builds up from here.

## 1. Goal

Develop a deep-learning model that segments SEM images of DP800 dual-phase steel into **ferrite** and **martensite**, and improve it, starting from the common baseline B0 (section 5). What counts is the validation result of your final configuration and how you got there:
- **Accuracy:** per-phase IoU, mean IoU, precision and recall.
- **Phase-area fraction:** how well the model's martensite area fraction per image matches the ground truth. This is the number a metallurgist reads from such an image.
- **Effort:** your time, compute and (for agents) LLM use.

There is no single right answer, and you are not expected to find a global optimum. Report the best configuration you observed, keep unsuccessful tries, and link each decision to the evidence behind it.

## 2. The material and the data

- **Material:** DP800, a dual-phase steel. Its microstructure consists of two phases, ferrite and martensite, imaged by scanning electron microscopy (SEM).
- **Data:** SEM fields with pixel-wise masks, from Zenodo record 11224127 (CC BY 4.0). Each field is a 512 × 512 grayscale image.
- **Labels:** 0 = ferrite, 1 = martensite, 255 = ignored (damage and a few border pixels). Pixels with 255 are excluded from training losses and from every score.
- **Split** (`data/splits/split_v2.json`): **143 train, 20 validation, 7 test** fields. Fields that show overlapping parts of the same micrograph are always in the same split.
  - **Train** fits the weights.
  - **Validation** guides every design decision and selects your final configuration.
  - **Test** is not available to you. Each track's final configuration is evaluated on it once, at the end, by the team. Never tune on it.
- **Class balance (training fields):** 72% of the labelled pixels are ferrite and 28% martensite. Per field, the martensite fraction ranges from 7% to 64%.

## 3. How results are scored

On the 20 validation fields, all pixels with label 255 left out:

| Score | Meaning |
|---|---|
| `iou_martensite`, `iou_ferrite`, `miou` | intersection over union per phase, and their mean, over all validation pixels |
| `precision_martensite`, `recall_martensite` | of the pixels predicted as martensite, the share that is martensite; of the true martensite pixels, the share found |
| `frac_err_pp` | mean over fields of (predicted − true) martensite area fraction, in percentage points. The fraction is martensite pixels ÷ non-ignored pixels. Negative means too little martensite |
| `frac_mae_pp` | mean over fields of the absolute fraction error, in percentage points |
| `precision_ferrite`, `recall_ferrite`, `frac_err_pp_ferrite`, `frac_mae_pp_ferrite` | the same for ferrite |
| `boundary_err_rate`, `interior_err_rate` | share of wrong pixels within 2 px of a true ferrite–martensite boundary, and everywhere else |
| `boundary_share_of_errors` | share of all wrong pixels that lie in that boundary band |
| `small_regions`, `small_regions_missed` | true martensite regions smaller than 200 px, and how many of them the prediction covers less than half of |
| `false_regions` | predicted martensite regions of which less than half is true martensite |

Every run also writes its validation predictions and an **error map** per field: red = martensite the model missed, blue = ferrite predicted as martensite, yellow = ignored pixels.

## 4. How to run a try

One try = one training run with a configuration, about 8 minutes of training on the V100 GPU, then prediction and scoring on the validation fields. One GPU job runs at a time.

- **Researcher (B1):** from the repo root on the TU Wien JupyterHub:
  ```bash
  python scripts/run_experiment.py --track B1 --set <setting>=<value> \
      --hypothesis "<what you expect, and why>" --idea "<short name>" \
      --source "<paper id, or 'own reasoning'>" --human-minutes <n>
  ```
- **Agents (B2, B3):** the same run, started for them once the critic approves their hypothesis card.

**What you may change:** only the settings menu below. No code changes.

| Setting | Options |
|---|---|
| `arch` | unet, unetplusplus, fpn |
| `encoder` | resnet18, resnet34, efficientnet-b0 (ImageNet-pretrained) |
| `loss` | ce, ce+dice, focal+dice |
| `martensite_weight` | 1, 2, 4 |
| `augment` | none, flips, flips+brightness, flips+brightness+scale |
| `crop` | 256, 512 |
| `lr` | 0.0001, 0.0003, 0.001 |
| `postprocess` | none, closing |

**Fixed for every track:** the split, the scoring, the GPU, and the budget: 8 minutes of training per try, 4 tries per track.

**Failed runs:** a run that crashes or runs longer than 15 minutes still counts as a try.

**Literature:** search and read papers with the shared literature tool. Same sources for every track.
- **Agents:** the researcher has the `search_papers` and `read_paper` tools. The main agent asks it with `ask_researcher`.
- **Researcher (B1):**
  ```bash
  python -m mh3.literature search "<query>" --why "<hypothesis>" --track B1 --try <n>
  python -m mh3.literature read <paper id> --question "<question>" --track B1 --try <n>
  ```

Before the first run, each agent track has a research phase with its own 12 literature calls. After that, at most 4 literature calls per try, the same for every track, and no other sources.

**AI use in B1:** not applicable, the team runs no B1 track.

<!-- menu-facts:start -->
### What each option does

These facts are read from the training code. They say what each option does.

**`arch`** and **`encoder`** pick the network from segmentation_models_pytorch (smp): `unet` is smp `Unet`, `unetplusplus` is smp `UnetPlusPlus`, `fpn` is smp `FPN`. Every model has 1 input channel and 2 output classes. The encoder starts from `imagenet` weights, the rest from random weights.

Parameters in millions: the whole model (in brackets: the encoder alone).

| arch | `resnet18` | `resnet34` | `efficientnet-b0` |
|---|---|---|---|
| `unet` | 14.3 (11.2) | 24.4 (21.3) | 6.3 (4.0) |
| `unetplusplus` | 16.0 (11.2) | 26.1 (21.3) | 6.6 (4.0) |
| `fpn` | 13.0 (11.2) | 23.1 (21.3) | 5.8 (4.0) |

**`loss`** is the training loss. Pixels with label 255 are left out of every term.
- `ce`: cross entropy per pixel. Each pixel's term is multiplied by the weight of its true class: 1 for ferrite, `martensite_weight` for martensite. The sum is divided by the sum of these weights.
- `ce+dice`: the `ce` term plus 1 × the Dice loss.
- `focal+dice`: the focal term plus 1 × the Dice loss. The focal term multiplies each pixel's weighted cross entropy by (1 − p)^2, where p is the predicted probability of the true class, and takes the plain mean over the pixels. There is no separate alpha factor.
- The Dice loss is the multiclass soft Dice loss of smp: for each class, 1 minus the Dice score of the predicted probabilities over all pixels of the batch, then the mean over ferrite and martensite. A class with no true pixel in the batch adds 0. It uses no class weights.

**`martensite_weight`** (1, 2, 4) is the class weight of martensite pixels in the cross entropy and focal terms. It does not enter the Dice loss.

**`augment`** changes each training field at random every time it is loaded. Validation fields are never changed. The steps of an option run in the order given.
- `none`: no change.
- `flips`: horizontal flip, then vertical flip.
- `flips+brightness`: horizontal flip, then vertical flip, then brightness and contrast.
- `flips+brightness+scale`: horizontal flip, then vertical flip, then brightness and contrast, then zoom.

The steps:
- horizontal flip: mirrors the field left to right, with probability 0.5.
- vertical flip: mirrors the field top to bottom, with probability 0.5.
- brightness and contrast: with probability 0.5, multiplies every pixel value by one factor from 0.8 to 1.2 (contrast) and adds one shift from −0.2 to 0.2 times 255, the largest 8-bit pixel value (brightness). The result is clipped to the 8-bit range. The label does not change.
- zoom: with probability 0.5, zooms the field about its centre by a factor from 0.8 to 1.2, drawn separately for width and height. The image is resampled by linear interpolation, the label by nearest neighbour. Where the zoomed field does not cover the frame, the image gets value 0 and the label 255, so those pixels are ignored.

**`crop`** sets the size of the training window.
- `256`: each time a field is loaded, one random 256 × 256 pixel window is cut from it (image and label). Each epoch draws new windows. The cut comes before the augment steps.
- `512`: the whole field, no cut.

With either crop, each epoch shuffles the 143 training fields and loads 17 batches of 8. The last 7 fields of the shuffled order are left out of that epoch.
Prediction on the validation fields always uses the whole field.

**`lr`** (0.0001, 0.0003, 0.001) is the start learning rate of the AdamW optimizer (weight decay 0.0001, batch size 8). Before every step the rate is set to lr × 0.5 × (1 + cos(π × t)), where t is the elapsed share of the 480 s training budget. It starts at lr and falls to near 0 at the end of the budget. There is no warm up.

**`postprocess`** changes the predicted labels after prediction. Training is the same for both options.
- `none`: the predicted labels are scored as they are.
- `closing`: a morphological closing of the predicted martensite: a dilation, then an erosion, both with a square 3 × 3 window. A ferrite pixel turns into martensite when the 3 × 3 window centred on it and the window centred on each of its 8 neighbours all contain martensite. At the edge of the field a window holds only the pixels inside the field. Martensite pixels stay martensite.

**Epochs in the time budget.** The epochs each option trains in the time budget are not measured on this platform yet. Section 5 gives the B0 count.

<!-- menu-facts source sha256: 64a7bfa48d1d4d4e89d3710c8d4e2000270a9e9facef4c4c5e1ce05643c432c4 -->
<!-- menu-facts:end -->

## 5. The baseline B0

**Configuration:** U-Net with a ResNet-34 encoder (ImageNet-pretrained), loss cross-entropy + Dice, martensite class weight 1, flip augmentation, full 512 × 512 fields (no cropping), learning rate 3·10⁻⁴, no post-processing. Fixed: AdamW (weight decay 10⁻⁴), batch size 8, cosine learning-rate decay over the 8-minute budget, mixed precision on the GPU, grayscale input. In the 8 minutes B0 trains 263–266 epochs on the V100; training stops at the time limit, not at an epoch count.

**Result** on the validation fields, 3 seeds (`results/split_v2/b0_summary.json`):

| Score | mean ± std |
|---|---|
| martensite IoU | 0.803 ± 0.001 |
| ferrite IoU | 0.916 ± 0.001 |
| mean IoU | 0.860 ± 0.001 |
| martensite precision / recall | 0.892 / 0.890 |
| martensite fraction error, mean absolute | 1.41 ± 0.20 pp |
| martensite fraction error, signed | −0.05 ± 0.09 pp |

Rerunning B0 with another seed moves martensite IoU by about ±0.002 (2 × std). Smaller differences between two tries cannot be told apart from chance. Per-field scores are in each run's `scores_val.json` (`results/split_v2/runs/`).

**When a change counts as an improvement** (the rule in `src/mh3/config.py`): a try is kept if martensite IoU rises by at least 0.005 and the martensite fraction error (`frac_mae_pp`) gets no more than 0.5 pp worse. The first try of a track is compared with the B0 mean, later tries with the best kept one.

## 6. What to record for every try

Before the run:
- **hypothesis:** what you expect to change, and why;
- **sources:** the papers it rests on, or "own reasoning".

After the run:
- **result:** the scores;
- **decision:** keep it or go back, and why.

Also record your effort:
- **B1:** your minutes (reading, thinking, analysis), with setup work recorded separately.
- **Agents:** LLM calls, tokens and time.

Failed and unhelpful tries stay in the log.

## 7. After the last try

⟦TEAM DECISION. *Proposed (Nick):* rerun the best configuration with 2 more seeds, so its result has a spread like B0's. Then the team scores it once on the 7 test fields. No tuning after that.⟧
