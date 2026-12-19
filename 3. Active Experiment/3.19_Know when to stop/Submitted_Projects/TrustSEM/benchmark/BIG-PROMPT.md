# BIG PROMPT round 3: measure each image better and know which one is badly measured
> English translation (17 Dec 2026). The prompt was given to the AI assistants in Spanish; the original text remains in the git history.

## Challenge
SEM images of high-chromium cast iron. Measure the area fraction of eutectic carbides, give a confidence and decide:
accept, request another view (high-dwell BSE, 25x more expensive; or SE) or abstain. The difficult cases must be recognised,
not almost everything discarded. The jury values understanding of the problem, physical meaning and robustness (rubric not published).

## Data and current method (measurements only)
3 specimens, 4 regions each (2 magnifications x 2 chemical etches), 1024 px crops, approximate masks.
Views per region: bse_low, bse_high, se_low, se_high. In bse_low the carbides are on average darker than the matrix,
but the grey level changes a lot from one image to another (there is no common threshold). Model: per-pixel random forest on 14 multiscale features
normalised by range within the image; fraction = pixels with p > 0.5. Internal validation: train with 1 specimen,
test on another (6 groups of 4 regions).
- Mean error: bse_low 13.96 pp; bse_high 13.20 pp.
- IoU: within the specimen 0.69; between specimens 0.59.
- With the best cut per image using the mask (unattainable): 6.0 pp.
- Risk = mean of 4p(1-p). Spearman risk-error within each group (bse_high): 0.0 0.0 0.0 0.4 1.0 0.8.
- Abstaining at 50 % by that risk (bse_high): 8.16 pp vs 13.20 at random; permuting the risk within each specimen: 9.20 (p=0.25).
- With bse_low: 12.37 vs 13.96 at random (p=0.23).

## Already tried to measure better or request another view (internal validation, error in pp; do not repeat it as is)
Controls: training mean 15.36 · always low view (Otsu) 15.67 · always high 14.41. Current baseline: 13.96.
- Thresholds (Otsu and fitted): they do not beat the mean. With SE views: 23-31.
- Regression from the histogram: 15.29 in its best variant.
- Baseline + more images from other microscopes and voltages: 15.01; only from the same microscope: 14.53.
- Baseline + SE and BSE as features: 14.81. Baseline + proportion correction (EM): 17.46. Baseline mixed 50/50 with the mean: 14.66.
- Baseline with a learned fixed probability cut: 22.14.
- Key fact: the baseline predicts almost a fixed number within each test specimen (std of prediction / std of truth = 0.2);
  the level depends on which specimen it was trained with. Removing the range normalisation: the spread rises to 1.14 but
  the error worsens to 19.06 and the correlation within the specimen falls from +0.25 to -0.08.
- Clustering pixels without labels (GMM per image, the random forest only chooses the cluster): 12.01 (seeds 12.02-12.22);
  per specimen 19.4 / 10.4 / 6.2 and it hardly follows the regions within each specimen.
- Requesting the expensive view according to the ambiguity of the random forest: 13.44 with 16x the cost; at random with the same cost: 13.51 +- 0.21.
- Requesting the expensive view according to the stability of the threshold: it did not beat chance.

- Round 3: affine on the mode 28.95; range computed on training 18.86; 3x3 median 13.71.
- Round 3, PROMISING (4 seeds): range + 8 global histogram features 13.34-13.99; range + local features without
  range 12.54-13.19. Both: spread ~0.40 and correlation per region ~+0.6 (baseline 0.20 and +0.25), but AsCast worsens from 16 to ~20.
- Note: Nital was taken at 0.3 µs and Vilella at 0.5 µs (etch and dwell go together). Accepting only Vilella: 11.73 at 50 %.

## Already tried as a doubt signal, without success
Stability of the threshold, disagreement between thresholds, noise, contrast, ridge regression of the error, cheap-expensive view disagreement,
predicted edges against gradient, correlation length, shape and size of blobs, perturbing the image (does not hold across seeds).
Ambiguity of the random forest: P2 passes with the expensive view in 3 seeds; P5 does not. It distinguishes the easy specimen, not regions.

## Restrictions
Less than 1 day. CPU, numpy/scipy/scikit-learn. Without using masks of the test specimen. The held-out evaluation has already been seen
and is no use for deciding. Few signals: the more are tried with 12 regions, the easier it is to hit by chance.

## Two missions
1. **Measure:** a way for the prediction to change with the AMOUNT of carbide in each image (not with its brightness).
2. **Doubt:** a signal, computable without a mask, that warns which specific image is badly measured.
With these data it may not be possible; saying so with evidence is a valid result. End with a sentence about the
physical meaning of what you found, which can be used for the summary. The pixel size is not calibrated: use pixels.
