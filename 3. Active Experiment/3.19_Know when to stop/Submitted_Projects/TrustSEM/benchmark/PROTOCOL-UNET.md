# Written protocol (preregistration): small U-Net with appearance augmentations (17 Dec ~02:00, BEFORE running)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers, rules and verdicts are unchanged.

**Hypothesis:** the per-pixel random forest fails on changing specimen because it learns "the level" of the training specimen. A small U-Net sees the SHAPE (large blocks versus fine specks)
and, trained with augmentations that change brightness, contrast and noise, should depend less on the gray level of each specimen. The literature uses it with little data but splitting the
images at random (the test tiles come from the same images); here it is tested across specimens.

**One single configuration (U1):** view bse_low; image normalized 1-99 (`normalize`); U-Net of 4 levels (16-32-64-128 channels, bottleneck 128, batch norm);
random crops of 192x192, batches of 12, 1500 steps, Adam lr 2e-3 with cosine, loss BCE + Dice; augmentations: flips and rotations of 90 degrees, gamma [0.7-1.4],
contrast [0.8-1.25], brightness +-0.12, Gaussian noise sigma 0.03. Seed 12345. Fraction = mean of (p > 0.5) over the complete image. Only bse_low, only internal bench.
**Counts as an improvement** if internal MAE <= 12.96 (B = 13.96) and no specimen worsens by more than 2 pp with respect to B. If it complies, it is repeated with seeds 1, 2 and 3.
Steps, sizes and augmentations are not adjusted after seeing the result. No test data in the training. The delivered method remains B.

## Result (17 Dec ~02:25): does NOT meet the rule
Internal MAE **12.95** (B 13.96; limit 12.96): it meets it by 0.01. Per specimen: AsCast **21.31** (B 15.95: **+5.36**), Q980_0h 8.00 (B 10.53), Q980_9h 9.53 (B 15.41).
It fails the criterion "no specimen worse than +2". 596 s, 0.61 GB of GPU. It is not repeated with other seeds. The pattern coincides with that of the filter by objects:
the methods that look at shape fix the heat-treated (Q980) ones (matrix with specks) and worsen AsCast (mid-gray carbides and grooves).
