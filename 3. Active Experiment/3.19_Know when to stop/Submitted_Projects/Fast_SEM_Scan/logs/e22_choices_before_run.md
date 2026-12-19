# E22: when the tool gives no answer, can a person with 100 dots finish the job? Choices fixed before any dot is placed

Written 2026-12-16 16:27 EST, before the dot page exists and before anyone has marked a dot.

## Why

The stop rule can end in "no answer". Materials labs have a standard way to finish by hand: lay a grid of points on the image and count how many fall on the phase (manual point counting, as in ASTM E562). Here the person's count can also correct the model's own number.

## Images

The images where the starter-only rule (E12, limit 2.5 points) gave no answer among the 35 fast BSE images from other microscopes: all rows with decision "abstain" in results/e12_seed_agreement_rule/other_sem_fast_bse_rows.csv at tau 2.5 (8 images). The person sees the slow BSE image of the pair, because the rule has already taken it when it gives up. Scored area, frame and official label: the same as in E12. None may be dropped.

## Dots

- 100 per image: a 10 x 10 grid of equal cells, the whole grid shifted by one random offset per image (fixed seed 22). Order of images shuffled with the same seed.
- The person marks each dot: carbide, not carbide, or on the edge / cannot tell. The last counts as one half, as point counting does for a point on a boundary.
- The page shows no model number, no model map and no official label. It records the time per image.
- If more than 30 dots on an image are "on the edge / cannot tell", the person also gives no answer for that image, and this is reported.

## Two estimates per image

1. Count: the mean of the 100 marks.
2. Correction: the model's final estimate plus the mean over the dots of (mark minus the three models' mean fused mask value at the dot).

**Main estimate: whichever of the two has the smaller standard error, computed from the dots alone** (spread of the marks against spread of the differences). No official label is used to choose. Both are always reported.

## Scoring

Error against the official fraction, per image, next to the error of the estimate the rule had when it gave up. Also: marks against the official label at the same dots, which separates "the person sees it differently" from "100 dots are too few"; and the error that perfect marks would give at the same dots.

**Reading fixed in advance.** "Helps": over the images the person answered, the mean error is at most 5 points and lower than the model's on the same images, and at most one image is more than 5 points off. Otherwise "does not help".

## Limits known now

- The official labels and the model errors of these fields had been seen before this was written. The person placing dots must not have looked at the labels; who they are and what they had seen is recorded.
- Several of the 8 images show the same field on two microscopes, so they are not 8 independent fields.
- One person, 100 dots: the sampling error alone is a few points.
- An earlier simulation used the official label as a perfect person (3.9 to 1.5 points on other images). A real person will do worse.
