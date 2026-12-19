# Preregistration: carbide area fraction with accept / request / abstain (challenge 3.19)

Written Mon 14 Dec 2026, 16:46 EST (UTC-05:00) = 21:46 UTC; last edited 16:49 EST = 21:49 UTC, before any model was trained. The file is fixed before the first held-out evaluation: its SHA-256 and the time are recorded in `logs/prereg_sha256.txt`, and it goes into the repository's first commit of our own. Anything changed after that is listed under Deviations, with the reason.

## 1. Status at the time of writing

- Before fixing the settings below we inspected the images and masks of all three specimens for the data checks: class names, reference fractions of the 1024 crops, registration between views, and the label noise floor. Each specimen is the held-out specimen of one fold, so this was a look at test masks. Nothing was fitted to it.
- We built a full-frame copy of the 12 regions with the starter's own `prepare()` (`--crop 0`, local files only). Its central window equals the standard crops exactly (48 of 48 images, 12 of 12 labels). The raw masks contain no pixel outside the seven-class palette.
- No model has been trained on challenge data except three 40-step timing runs (`outer_AsCast`, seed 0, one per data-loader option), which were deleted and produced no predictions. Every pipeline check that involved real training (loss, resume, prediction, queue) ran on the starter's synthetic demo data. No held-out number of our own exists.
- Training starts the night of Mon 14 Dec 2026, before the official start on Tue 15 Dec (team decision). The README will state when each model was trained, from `logs/training_log.csv`.

## 2. Task, split and scoring

- Leave one specimen out, using the starter's `Dataset.folds()` (Detail and Overview regions of a specimen always stay together). The outer model for specimen S trains on all regions of the other two specimens. The inner model for S trains on S only and gives cross-fitted predictions on the other two.
- Evaluation is on the standard central 1024 x 1024 crop. Fraction = mean(p > 0.5) of the probability map averaged over the 8 test-time transforms. Error = |predicted - reference| in percentage points (pp).
- Aggregation uses the starter's `summarize()`: regions within a specimen, then specimens. MAE over all 12 regions (forced answer) is always reported beside the accepted-region MAE, with coverage and both wrong-stop rates.
- IoU is reported with the sentence: "IoU is limited by view-to-label offsets of up to about 20 pixels in some regions."

## 3. Predictions

- **H1.** A U-Net trained on two specimens gets held-out fraction MAE below 14.26 pp from `bse_low` alone. Target: at or below 5 pp.
- **H2.** Adding `se_low` reduces error more per unit cost than adding `bse_high`.
- **H3.** High dwell helps only regions whose low-dwell error comes from noise at phase boundaries, not regions with a contrast- or etchant-driven bias.
- **H4.** Detector disagreement predicts held-out fraction error better than the starter's three features.
- **H5 (physics, revised after the reference fractions were seen).** In the two heat-treated specimens, false carbide pixels fall mainly on secondary carbides (Detail regions: class `SecondaryCarbides_Q980`; Overview regions: class `TemperedMartensite_Q980_inclSecCarb`), more than their area share would give by chance.
- **H6.** As-cast has the largest held-out error: its model sees only heat-treated specimens, and both of its matrix phases are absent from training. Predicted order of held-out error: as-cast worst, Q980_0h middle (retained austenite unseen), Q980_9h best (every phase seen).

**Kill check** (outer models, seed 0, `bse_low` alone, all-region MAE): 14.26 pp or more fails H1. The single named rescue is then a retrain with intensity inversion added, recorded as a deviation; if that also fails we switch challenge. Between 5 and 14.26 pp we continue. At or below 5 pp the target is met; if every region is within 2 pp we add the simulated-noise stress test on `bse_low`, labelled as simulated. A prediction that fails is reported as a result.

## 4. Fixed settings

Values are taken from `src/ours/common.py` (`SETTINGS`). "NW" marks values inherited unchanged from the nanowire training script (code reuse, disclosed); none was tuned on challenge data.

| Item | Setting |
|---|---|
| Model | smp 0.6.0 U-Net, ResNet-34 encoder, ImageNet weights (NW); 1 input channel (smp folds the RGB first-layer filters), 1 output logit |
| Training pixels | Full frames (about 1760-2020 x 1960-2890 px) of the training specimens' regions, all four views, one view-agnostic model; each region's single binary label for all its views |
| Sampling | Per patch: region uniform, view uniform, crop position uniform |
| Patch, scale | 512 x 512; scale s ~ U(0.8, 1.25): a crop of round(512/s) px is resized to 512 (image bilinear; label and ignore map nearest, same pixel-centre convention) |
| Geometry | Left-right flip p 0.5 and up-down flip p 0.5 (NW); rotation k x 90 deg, k uniform in {0, 1, 2, 3} |
| Gamma | p 0.3, gamma ~ U(0.7, 1.5), on [0, 1] intensities before normalisation (NW) |
| Normalisation | z-score with the mean and std of one 1024 x 1024 window of the same image that contains the patch (std + 1e-6); at inference, the whole 1024 crop being predicted |
| Contrast, brightness | Always, after normalisation, never undone: x c, c ~ U(0.75, 1.25); + b, b ~ U(-0.2, 0.2) z units (NW) |
| Blur, noise | Gaussian blur p 0.2, sigma ~ U(0.5, 1.0) px; additive Gaussian noise p 0.15, sigma ~ U(0, 0.1) z units (NW) |
| Intensity inversion | None |
| Ignore band | Pixels within 2 px of a label boundary: dilate(label) XOR erode(label) with a Euclidean disk of radius 2 (13 pixels); image edges are not boundaries; computed at full resolution before augmentation and carried through every geometric transform. Excluded from BCE and Dice. No mask pixel lacks a valid class, so nothing else is ignored |
| Loss | BCE (mean over non-ignored pixels) + soft Dice (one batch Dice, +1 smoothing), equal weight (NW) |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-4; linear warm-up over min(500, steps/10) = 400 steps multiplied by a cosine from step 0 to zero at the last step; gradient-norm clip 12.0; float16 mixed precision (NW) |
| Length | 4000 steps, batch 8 (32,000 patches); checkpoint every 500 steps |
| Model selection | None. No validation set, no early stopping; the weights after step 4000 are the model. Only training loss is logged |
| Test-time augmentation | 8 transforms (4 rotations x left-right flip), mean of sigmoid probabilities; threshold 0.5 |
| Training seeds | 0 for the three outer and three inner models (primary analysis); 1 and 2 for the three outer models only (run-to-run spread, E10). A gain smaller than the range over seeds is not claimed |

**Known risk of the ignore band.** On the starter's synthetic demo (band = 36 % of pixels) the 2 px band made the model over-call carbide by about half a pixel along boundaries, a 5-7 pp over-estimate there, against about 1 pp with no band. On the real training regions the band covers 0.6-4.0 % of pixels, so we expect a positive fraction bias of roughly 0.1-0.85 pp, the size of the label noise floor. We keep the band at 2 px (chosen for the view-to-label offsets, not tuned) and will report the signed held-out error so this bias is visible.

## 5. Fusion

After any upgrade the estimate uses every view acquired so far. Before probability maps are averaged, the integer shift between each added view's map and the `bse_low` map is estimated by normalised cross-correlation of the probability maps (image-only, no label) within +-32 px. The shift is applied if the peak is at least 0.3 and not on the edge of the search window. If any pair fails this test, the estimate is the mean of the per-view fractions and no fused pixel map is produced. Detector disagreement is measured after the same alignment.

Optional signed-bias correction per view: fitted inside each outer fold on that fold's cross-fitted (inner) predictions, and used in a fold only if it lowers that fold's cross-fitted error. Table 1 (E1) is reported without it.

## 6. Decision rule (order fixed by cost)

1. Acquire `bse_low`. Accept if the predicted error is at most 5 pp (tolerance).
2. Otherwise acquire `se_low`, fuse, rescore; accept if within tolerance.
3. Otherwise, if the budget allows, acquire `bse_high`, fuse, rescore; accept if within tolerance.
4. Otherwise abstain.

Each stage has its own small risk model. Stage 1 uses single-view features only.

## 7. Reliability check

Candidate features (plan 5.3): detector disagreement (|f_BSE - f_SE| and the share of pixels where the two masks differ); share of pixels with 0.3 < p < 0.7; threshold sensitivity f(p > 0.4) - f(p > 0.6); spread of the fraction over the 8 test-time transforms; boundary length per area of the predicted mask; Soft Dice Confidence (formula to be taken from arXiv:2402.10665 before use); the starter's image noise and contrast features (baseline comparison).

Form: ridge regression on at most 2 features (standardised, penalty 1, intercept unpenalised, as in the starter's `QualityGate`), or one score with a threshold. **The choice among candidates and every fitted number is made separately inside each outer fold, from that fold's 8 cross-fitted training regions** (region of specimen A predicted by inner_B and vice versa; inner predictions on the held-out specimen are not used in that fold), by leave-one-region-out absolute error of the predicted error. Ties go to fewer features (with 8 points per fold, larger models would be chosen by noise). Fallback: detector disagreement alone. At stage 1, where detector disagreement does not exist, the fallback is the fold's mean cross-fitted error. We report what each fold chose. Known mismatch: inner models saw one specimen, outer models two, so inner errors are probably larger and limits fitted on them are cautious.

## 8. Controls and budgets

- Block A: the starter's published numbers (threshold predictor). Block B, all on our segmenter: always-low, always-high, always-SE-low, always BSE+SE-low, equal-cost random, training mean, our rule. Claims about the stop rule come only from block B.
- Random arm: in a fold each of the 4 regions gets stop, +`se_low`, or +`se_low`+`bse_high` (81 assignments). Draws are uniform over the assignments with the same total cost as ours, seeds 0-19, plus the exact mean, minimum and maximum over all equal-cost assignments.
- Random-abstention control at equal coverage, enumerated exactly.
- Declared budgets (mean extra cost per region, in units of one low view): 0 (low only), 1 (`se_low` for all), then 25 %, 50 % and 100 % of regions upgraded to high dwell.
- The SE image is counted both ways: charged as its own image (as in `Replay`) and free (as if recorded in the same scan).

## 9. Error bar

Default: the plain bound "largest cross-fitted error seen on the training specimens", with the label noise floor (0.2-0.6 pp Detail, 0.8-1.7 pp Overview per 1 px boundary shift) beside it. The interval `fraction +- q x (eps + risk)`, with q from the cross-fitted training residuals, is used only if tier 2 is finished by Wed 16 Dec, 3 PM EST. With 8 calibration regions the highest nominal coverage is 8/9; we target 80 % and report observed coverage as a count out of 12.

## 10. What we do not do

- No intensity inversion (it is the single rescue attempt if the kill check fails, recorded as a deviation).
- No tuning on held-out masks; no validation-based selection of any kind.
- No file of a held-out specimen, from any microscope or voltage, in training for that fold.

## 11. Leakage checklist (tick before every held-out run)

- [ ] The held-out specimen's masks were not opened while choosing any setting.
- [ ] Normalisation uses only the image itself.
- [ ] The reliability check and the interval were fitted on inner (cross-fitted) predictions of training specimens only.
- [ ] `Replay` is the only way the decision rule sees test images; it never receives a `Dataset`.
- [ ] Settings match this file. Any change after an outer run is listed in the README as a deviation, with the reason.
- [ ] Detail and Overview regions of a specimen are always in the same fold.
- [ ] Every data-driven choice was made inside its own outer fold, from that fold's two training specimens. Nothing was chosen from results pooled over all three specimens.
- [ ] Policy comparisons use the same segmenter for every arm.
- [ ] No file of the held-out specimen, from any microscope or voltage, was used in training that fold.
- [ ] This file was fixed before the first held-out evaluation (hash and time in `logs/prereg_sha256.txt`; commit history where available), and the README states when each model was trained.

## Deviations

Sections 1 to 11 are unchanged since the hash recorded on Mon 14 Dec 2026, 16:49 EST (`logs/prereg_sha256.txt`, commit `dbf4c5f`). Only this section has been edited since.

**D1. Second arm for the stop rule: BSE only.** Approved by Neal on Tue 15 Dec 2026, 00:46 EST (05:46 UTC).

- What: beside the preregistered order (`bse_low` -> `se_low` -> `bse_high` -> abstain), which stays the primary analysis, we report a second arm `bse_low` -> `bse_high` -> abstain, with the same tolerance, risk-model form and per-fold fitting. The reliability check therefore also scores the state `bse_low + bse_high`.
- Why: on the as-cast specimen the outer models over-call carbide in `se_low` (held-out error 7.08, 14.96 and 14.08 pp for seeds 0, 1, 2), so the preregistered order can pay for an SE image that makes the estimate worse.
- When, against what had been seen: proposed Mon 14 Dec, 19:41 EST (`logs/proposed_deviations.md`, P1), after E1 and the seed spread and before any fusion result. Approved after E2 (fusion) had been seen, and before the reliability check (E3) or the stop rule (E4) had been run on challenge data.
- Status of the evidence: this arm is post hoc with respect to the single-view and fusion results and is labelled so wherever it is reported. Claims about the preregistered rule come from the preregistered order only.

**D2. Matched-seed replication of the reliability check and the stop rule (an extension).** Entered Tue 15 Dec 2026, 01:06 EST (06:06 UTC), under Neal's instruction of that night to continue without asking; before any inner model of seed 1 or 2 was trained.

- What: the three inner models are also trained with seeds 1 and 2 (same settings, section 4). E3 and E4 are then repeated with matched seeds: risk models fitted on the inner models of seed s and applied to the outer models of seed s, for s = 1 and 2. Both view orders are run.
- Why: the primary analysis fits the risk models on inner seed 0 and applies them to all three outer seeds. That tests whether one set of fitted models transfers to other outer models, but not whether the fitting and selection themselves are stable. Three matched replications test that.
- When, against what had been seen: after E1, the seed spread, E2, E3, E4 (both orders) and E6 had been run and read. This replication is therefore post hoc. It is reported beside the primary analysis whatever it shows, and it does not replace it.
- Nothing else changes: same candidates, selection rule, tolerance, budgets and controls.
